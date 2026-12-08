import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
import random
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.model_selection import GroupKFold

seed = 1991 # for reproductibility
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Hyperparameters
SEQ_LEN = 96
DT = 0.25
BATCH_SIZE = 32
EPOCHS = 400
PATIENCE = 3
MIN_DELTA = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_COVARS = ["WT","CREAT","BURN","ICU","OBESE","AGE","SEX","CMIN_YEST1","TAD1","CMIN_YEST2","TAD2","CMIN_YEST3","TAD3","CMIN_YEST4","TAD4","CMIN_YEST5","TAD5","CMIN_YEST6","TAD6","CMIN_YEST7","TAD7","CMIN_YEST8","TAD8","CMIN_YEST9","TAD9","CMIN_YEST10","TAD10"]

# Hyperparameter grid to tune
hidden_sizes = [128, 256, 512]
lstm_layers_list = [2]
encoder_hidden_list = [128, 256]
encoder_layers_list = [1]
lrs = [0.001, 0.01]


ROOT = Path(__file__).resolve().parents[2]

TRAIN =(ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/AMOX_TRAIN_inter_SMINN.csv")
TEST  = (ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/AMOX_VALID_inter_SMINN.csv")

train_df = pd.read_csv(TRAIN)
test_df = pd.read_csv(TEST)
MAX_OBS = 10

# Format data
def build_sequences(df):

    sequences = []

    for ID, g in df.groupby("ID"):

        today = g.sort_values("TIME").reset_index(drop=True)

        seq_ipred = (
            today["IPRED"]
            .values[:SEQ_LEN]
            .reshape(SEQ_LEN, 1))

        seq_rate = (
            today["RATE"]
            .values[:SEQ_LEN]
            .reshape(SEQ_LEN, 1))

        covars_seq = (
            today[BASE_COVARS]
            .values[:SEQ_LEN])

        obs_conc = np.zeros((MAX_OBS, 2), dtype=np.float32)

        obs_times = (
            today.loc[today["FLAG"] == 1, "TIME"]
            .iloc[:MAX_OBS]
            .values)

        for i, t in enumerate(obs_times):

            idx = int(t / DT)

            if idx < len(today):
                c = today.iloc[idx]["Y"]
            else:
                c = 0.0

            obs_conc[i] = [t / 24.0, c]

        sequences.append({
            "ID": ID,
            "covars_seq": covars_seq.astype(np.float32),
            "seq_rate": seq_rate.astype(np.float32),
            "obs_conc": obs_conc.astype(np.float32),
            "seq_ipred": seq_ipred.astype(np.float32)

        })

    return sequences


train_sequences = build_sequences(train_df)
test_sequences = build_sequences(test_df)

def sequences_to_dataset(sequences):
    covars_seq = np.array([s["covars_seq"] for s in sequences])
    seq_rate = np.array([s["seq_rate"] for s in sequences])
    obs_conc = np.array([s["obs_conc"] for s in sequences])
    seq_ipred = np.array([s["seq_ipred"] for s in sequences])

    dataset = TensorDataset(
        torch.tensor(covars_seq, dtype=torch.float32),
        torch.tensor(seq_rate, dtype=torch.float32),
        torch.tensor(obs_conc, dtype=torch.float32),
        torch.tensor(seq_ipred, dtype=torch.float32))

    return dataset

class LSTM_IPRED(nn.Module):

    def __init__(
        self,
        base_input_size,
        hidden_size=256,
        encoder_hidden=128,
        lstm_layers=2,
        encoder_layers=1,
        seq_len=SEQ_LEN):

        super().__init__()

        self.seq_len = seq_len

        self.encoder = nn.LSTM(

            input_size=2,
            hidden_size=encoder_hidden,
            num_layers=encoder_layers,
            batch_first=True)

        # Main LSTM
        self.lstm = nn.LSTM(
            input_size=base_input_size + encoder_hidden,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True)

        self.readout = nn.Linear(hidden_size, 1)

    def forward(
        self,
        covars_seq,
        rate_seq,
        obs_conc):

        # Observation encoder
        _, (h, _) = self.encoder(obs_conc)
        context = h[-1]

        # Repeat over time
        context_exp = context.unsqueeze(1).repeat(
            1,
            self.seq_len,
            1)

        # Inputs
        x = torch.cat([
            covars_seq,
            rate_seq,
            context_exp], dim=2)

        # LSTM

        out, _ = self.lstm(x)

        ipred_seq = self.readout(out)

        return ipred_seq

# LOSS
def curve_loss(pred, true):

    EPS = 1e-6

    pred = pred.squeeze(-1)
    true = true.squeeze(-1)

    pred = torch.clamp(pred, min=EPS)
    true = torch.clamp(true, min=EPS)

    loss = torch.mean(
        (torch.log(pred) - torch.log(true)) ** 2)

    return loss


def pk_loss(pred, true):
    return curve_loss(pred, true)

# Train one fold
def train_one_fold(
    train_sequences,
    val_sequences,
    hidden_size,
    lstm_layers,
    encoder_hidden,
    encoder_layers,
    lr,
    device=DEVICE):

    # Data
    train_ds = sequences_to_dataset(train_sequences)
    val_ds = sequences_to_dataset(val_sequences)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True)

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False)

    # Model
    base_input_size = len(BASE_COVARS) + 1
    model = LSTM_IPRED(
        base_input_size=base_input_size,
        hidden_size=hidden_size,
        encoder_hidden=encoder_hidden,
        lstm_layers=lstm_layers,
        encoder_layers=encoder_layers
    ).to(device)

    # Adam optimizer
    opt = torch.optim.Adam(
        model.parameters(),
        lr=lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=0.5,
        patience=2)

    # Early stopping
    best_val_loss = float("inf")
    bad_epochs = 0

    # Epoch loop
    for ep in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0.0
        for (
            covars_seq,
            rate_seq,
            obs_conc,
            seq_ipred_true
        ) in train_loader:

            covars_seq = covars_seq.to(device)
            rate_seq = rate_seq.to(device)
            obs_conc = obs_conc.to(device)
            seq_ipred_true = seq_ipred_true.to(device)
            opt.zero_grad()
            seq_pred = model(
                covars_seq,
                rate_seq,
                obs_conc)

            loss = pk_loss(
                seq_pred,
                seq_ipred_true)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                10.0)

            opt.step()

            train_loss += (
                loss.item() * covars_seq.size(0))

        train_loss /= len(train_ds)

        # Validation
        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for (
                covars_seq,
                rate_seq,
                obs_conc,
                seq_ipred_true
            ) in val_loader:

                covars_seq = covars_seq.to(device)
                rate_seq = rate_seq.to(device)
                obs_conc = obs_conc.to(device)
                seq_ipred_true = seq_ipred_true.to(device)
                seq_pred = model(
                    covars_seq,
                    rate_seq,
                    obs_conc)

                loss = pk_loss(
                    seq_pred,
                    seq_ipred_true)

                val_loss += (
                    loss.item() * covars_seq.size(0))

        val_loss /= len(val_ds)
        scheduler.step(val_loss)

        print(
            f"Epoch {ep+1:03d} | "
            f"Train={train_loss:.6f} | "
            f"Val={val_loss:.6f}")

        # Early stopping

        if best_val_loss - val_loss > MIN_DELTA:
            best_val_loss = val_loss
            bad_epochs = 0

        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("Early stopping")
                break
    return best_val_loss

# CROSS VALIDATION
def cross_validate(sequences):

    results = []
    best_cfg = None
    best_loss = float("inf")
    groups = [s["ID"] for s in sequences]
    gkf = GroupKFold(n_splits=5)

    # Grid search
    for hidden_size in hidden_sizes:

        for lstm_layers in lstm_layers_list:
            for encoder_hidden in encoder_hidden_list:
                for encoder_layers in encoder_layers_list:
                    for lr in lrs:
                        fold_losses = []

                        # Folds
                        for fold, (
                            train_idx,
                            val_idx
                        ) in enumerate(
                            gkf.split(
                                sequences,
                                groups=groups
                            )
                        ):

                            print("\n")
                            print("=" * 60)

                            print(
                                f"Fold {fold+1}")

                            print("=" * 60)

                            train_sequences_fold = [

                                sequences[i]
                                for i in train_idx]

                            val_sequences_fold = [

                                sequences[i]
                                for i in val_idx]

                            val_loss = train_one_fold(

                                train_sequences=train_sequences_fold,
                                val_sequences=val_sequences_fold,
                                hidden_size=hidden_size,
                                lstm_layers=lstm_layers,
                                encoder_hidden=encoder_hidden,
                                encoder_layers=encoder_layers,
                                lr=lr)

                            fold_losses.append(val_loss)

                        # Mean CV loss
                        mean_loss = np.mean(fold_losses)

                        results.append({

                            "hidden_size": hidden_size,
                            "lstm_layers": lstm_layers,
                            "encoder_hidden": encoder_hidden,
                            "encoder_layers": encoder_layers,
                            "lr": lr,
                            "cv_loss": mean_loss
                        })

                        print("\n")
                        print(
                            f"H={hidden_size} | "
                            f"LSTM={lstm_layers} | "
                            f"ENC={encoder_hidden} | "
                            f"LR={lr}")

                        print(
                            f"CV LOSS = {mean_loss:.6f}")

                        # Best config
                        if mean_loss < best_loss:

                            best_loss = mean_loss
                            best_cfg = {

                                "hidden_size": hidden_size,
                                "lstm_layers": lstm_layers,
                                "encoder_hidden": encoder_hidden,
                                "encoder_layers": encoder_layers,

                                "lr": lr}

    # Export results

    results_df = pd.DataFrame(results)
    results_df.to_csv(

        "LSTM10_tuning.csv",
        index=False)

    print("\n")
    print("=" * 60)
    print("BEST CONFIGURATION")
    print("=" * 60)

    print(best_cfg)

    print(
        f"Best CV loss: {best_loss:.6f}")

    return best_cfg

if __name__ == "__main__":

    best_cfg = cross_validate(
        train_sequences)

    print("\n")
    print("Best configuration:")
    print(best_cfg)