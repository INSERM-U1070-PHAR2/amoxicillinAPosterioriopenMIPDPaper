import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
import random
from pathlib import Path

seed = 1991 # for reproductibility
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Hyperparameters
SEQ_LEN = 96 # 96 time points for a 24 hour period
DT = 0.25 # A concentration every 15 minutes
BATCH_SIZE = 32
LR = 1e-3 # learning rate
EPOCHS = 400
HIDDEN_SIZE = 512 # Number of neurons in a hidden layer
ENCODER_HIDDEN = 128 # Size of the encoder for past concentrations
LSTM_LAYERS = 2 # Number of hidden layers
PATIENCE = 3 # Patience for number of epochs with lower than min_delta improvement before termination of the training
MIN_DELTA = 0.001 # Minimum improvement in the loss before termination of the training

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Covariates
BASE_COVARS = ["WT","CREAT","BURN","ICU","OBESE","AGE","SEX","CMIN_YEST1","TAD1","CMIN_YEST2","TAD2","CMIN_YEST3","TAD3","CMIN_YEST4","TAD4","CMIN_YEST5","TAD5","CMIN_YEST6","TAD6","CMIN_YEST7","TAD7","CMIN_YEST8","TAD8","CMIN_YEST9","TAD9","CMIN_YEST10","TAD10"]

ROOT = Path(__file__).resolve().parents[3]

# Import training and test data
TRAIN =(ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/AMOX_TRAIN_inter_SMINN.csv")
TEST  = (ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/AMOX_VALID_inter_SMINN.csv")

# Format data
def build_sequences(df):
    sequences = []

    for ID, g in df.groupby("ID"):
        today = g.reset_index(drop=True)

        seq_ipred  = today["IPRED"].values[:SEQ_LEN].reshape(SEQ_LEN, 1)
        seq_rate   = today["RATE"].values[:SEQ_LEN].reshape(SEQ_LEN, 1)
        covars_seq = today[BASE_COVARS].values[:SEQ_LEN]

        # Observation times (first 10 flagged time values)
        obs_times = today.loc[today["FLAG"] == 1, "TIME"].iloc[:10].values

        obs_conc = []

        for t in obs_times:
            
            # Convert TIME to row index
            idx = int(t / DT)

            if idx < len(today):
                c = today.iloc[idx]["Y"]
            else:
                c = 0.0

            obs_conc.append([t / 24.0, c])

        obs_conc = np.array(obs_conc)

        sequences.append({
            "ID": ID,
            "seq_ipred": seq_ipred,
            "seq_rate": seq_rate,
            "covars_seq": covars_seq,
            "obs_conc": obs_conc
        })

    return sequences

def sequences_to_dataset(sequences):

    covars_seq = np.array([s["covars_seq"] for s in sequences])
    seq_rate   = np.array([s["seq_rate"] for s in sequences])
    obs_conc = np.array([s["obs_conc"] for s in sequences])
    seq_ipred  = np.array([s["seq_ipred"] for s in sequences])

    return TensorDataset(
        torch.tensor(covars_seq, dtype=torch.float32),
        torch.tensor(seq_rate, dtype=torch.float32),
        torch.tensor(obs_conc, dtype=torch.float32),
        torch.tensor(seq_ipred, dtype=torch.float32))

# LSTM model
class LSTM_IPRED(nn.Module):
    def __init__(self, base_input_size, hidden_size=512, encoder_hidden=128):
        super().__init__()

        self.seq_len = SEQ_LEN

        self.encoder = nn.LSTM(
            input_size=2,
            hidden_size=ENCODER_HIDDEN,
            batch_first=True)
       
        # Main LSTM
        self.lstm = nn.LSTM(
            input_size=base_input_size + encoder_hidden,
            hidden_size=hidden_size,
            num_layers=LSTM_LAYERS,
            batch_first=True)

        self.readout = nn.Linear(hidden_size, 1)

    def forward(self, covars_seq, rate_seq, obs_conc):
        batch_size = covars_seq.size(0)

        # Encode observed concentrations
        _, (h, _) = self.encoder(obs_conc)
        context = h[-1]

        context_exp = context.unsqueeze(1).repeat(1, self.seq_len, 1)

        x = torch.cat([covars_seq, rate_seq, context_exp], dim=2)

        out, _ = self.lstm(x)
        ipred_seq = self.readout(out)

        return ipred_seq

# Loss for the whole time-concentration curve (log mean squared error)
def curve_loss(pred, true):

    EPS = 1e-6 # To avoid 0 concentrations for computation

    pred = pred.squeeze(-1)
    true = true.squeeze(-1)

    pred = torch.clamp(pred, min=EPS)
    true = torch.clamp(true, min=EPS)

    return torch.mean((torch.log(pred) - torch.log(true))**2)

# Loss on secondary PK parameters on the curve
def pk_loss(pred, true, dt):

    loss = curve_loss(pred, true)

    return loss

# Load training and test data
train_df = pd.read_csv(TRAIN)
test_df  = pd.read_csv(TEST)
train_df = train_df.query('MODEL_COHORT != "FOURNIER"')
test_df = test_df.query('MODEL_COHORT == "FOURNIER"')

train_seqs = build_sequences(train_df)
test_seqs  = build_sequences(test_df)

train_ds = sequences_to_dataset(train_seqs)
test_ds  = sequences_to_dataset(test_seqs)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# Train the model
base_input_size = len(BASE_COVARS) + 1   # covariates + rate

model = LSTM_IPRED(
    base_input_size=base_input_size,
    hidden_size=HIDDEN_SIZE,
    encoder_hidden=ENCODER_HIDDEN
).to(DEVICE)

opt = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    opt, factor=0.5, patience=2)

best_loss = float("inf")
bad_epochs = 0

for ep in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for covars_seq, rate_seq, obs_conc, seq_ipred_true in train_loader:
        covars_seq = covars_seq.to(DEVICE)
        rate_seq = rate_seq.to(DEVICE)
        seq_ipred_true = seq_ipred_true.to(DEVICE)
        obs_conc = obs_conc.to(DEVICE)

        opt.zero_grad()
        seq_pred = model(covars_seq, rate_seq, obs_conc)
        loss = pk_loss(seq_pred, seq_ipred_true, DT)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()

        total_loss += loss.item() * covars_seq.size(0)

    epoch_loss = total_loss / len(train_ds)
    scheduler.step(epoch_loss)

    print(f"Epoch {ep+1} | RMSE: {epoch_loss:.6f}")

    if best_loss - epoch_loss > MIN_DELTA:
        best_loss = epoch_loss
        bad_epochs = 0
        torch.save(model.state_dict(), "lstm_model10.pt") # In the end, the best model will be saved, not the model from the last epoch
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f"Early stopping at epoch {ep+1}")
            break

# Test
# Reload the just exported best model
model.load_state_dict(torch.load("lstm_model10.pt"))
model.eval()

results = []
time_vec = np.arange(0, SEQ_LEN) * DT
seq_id_list = [s["ID"] for s in test_seqs]
idx = 0

with torch.no_grad():
    for covars_seq, rate_seq, obs_conc, seq_ipred_true in test_loader:
        covars_seq = covars_seq.to(DEVICE)
        rate_seq = rate_seq.to(DEVICE)
        obs_conc = obs_conc.to(DEVICE)

        seq_pred = model(covars_seq, rate_seq, obs_conc)

        seq_pred = seq_pred.cpu().numpy().squeeze(-1)
        seq_true = seq_ipred_true.numpy().squeeze(-1)

        for b in range(seq_pred.shape[0]):
            ID = seq_id_list[idx]
            for t in range(SEQ_LEN):
                results.append({
                    "ID": ID,
                    "TIME": float(time_vec[t]),
                    "IPRED_TRUE": seq_true[b, t],
                    "IPRED_PRED": seq_pred[b, t]
                })
            idx += 1

# Export the results to the working directory
results_df = pd.DataFrame(results)
results_df.to_csv("LSTM_10.csv", index=False)

