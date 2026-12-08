import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import math
import os
import random
from pathlib import Path
import torch.nn.functional as F
import copy
import matplotlib.pyplot as plt

seed = 1989 # for reproductibility
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Hyperparameters
DEVICE = torch.device("cpu")

ROOT = Path(__file__).resolve().parents[2]
TRAIN =(ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/AMOX_TRAIN_inter_SMINN.csv")
TEST  = (ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/AMOX_VALID_inter_SMINN.csv")


SEQ_LEN = 96 # number of samples in today's time-concentration curve
DT = 0.25  # sampling interval (hours)
LR = 0.005 # learning rate
EPOCHS = 200
BATCH_SIZE = 32
PRINT_EVERY = 10
N_OBS = 10 # 10 concentration measurements incorporated
HIST_INPUT_DIM = 2  # concentration + serum creatinine
HIST_HIDDEN = 128 # Hidden layer size

# Scaling for the different losses so they have the same magnitude
theta_scale = 1.0
data_scale = 1.0
obs_scale = 1.0

W_DATA = 1.0 # weight for the concentration curve loss
W_THETA = 1.0 # weight for the primary PK parameter loss
W_OBS = 0 # weight for deviations from the observed concentrations

# Define covariates + dosing scheme
COVARIATES = ["WT","CREAT","BURN","ICU","OBESE","AGE","SEX","DOSE_ADM","FREQ","DUR"]

# Loss for the whole time-concentration curve
def curve_loss(pred, true):

    EPS = 1e-6 # To avoid zero concentrations at loss computation

    pred = pred.squeeze(-1)
    true = true.squeeze(-1)

    pred = torch.clamp(pred, min=EPS)
    true = torch.clamp(true, min=EPS)

    return torch.mean((torch.log(pred) - torch.log(true))**2)

# Loss for the observed concentrations
def obs_loss(pred_seq, obs_values, obs_idx):

    pred_seq = pred_seq.squeeze(-1)

    pred_obs = torch.gather(
        pred_seq,
        dim=1,
        index=obs_idx)

    obs_values = torch.clamp(obs_values, min=1e-6)
    pred_obs   = torch.clamp(pred_obs, min=1e-6)

    return torch.mean(
        (torch.log(pred_obs) - torch.log(obs_values))**2)

# Loss for primary PK parameters
def log_mse(pred, true, eps=1e-6):
    return torch.mean((torch.log(pred + eps) - torch.log(true + eps))**2)

# Loss on secondary PK parameters (normalized MSE) with the curve loss included
def pk_loss(pred, true, dt):

    loss = curve_loss(pred, true)

    return loss

# Helper function for Runge-Kutte 4 ODE solver
def two_comp_rhs(A, CL, Vc, Q, Vp, r):

    A1 = A[:,0]
    A2 = A[:,1]

    C1 = A1 / Vc.squeeze(-1)
    C2 = A2 / Vp.squeeze(-1)

    dA1 = r - CL.squeeze(-1)*C1 - Q.squeeze(-1)*(C1-C2)
    dA2 = Q.squeeze(-1)*(C1-C2)

    return torch.stack([dA1,dA2], dim=1)

# ODE simulation for a two compartment model with linear elimination
def simulate_two_compartment_seq_with_rate(CL, Vc, Q, Vp, rate_seq, dt, n_burn_days=5):

    batch = CL.shape[0]
    T = rate_seq.shape[1]

    # Burn-in phase to make sure the simulation is at steady-state
    burn_rate_seq = rate_seq.repeat(1, n_burn_days)

    A1 = torch.zeros(batch, device=CL.device)
    A2 = torch.zeros(batch, device=CL.device)

    A = torch.stack([A1, A2], dim=1)

    burn_steps = burn_rate_seq.shape[1]

    for t in range(burn_steps):

        r = burn_rate_seq[:, t]

        k1 = two_comp_rhs(A, CL, Vc, Q, Vp, r)
        k2 = two_comp_rhs(A + 0.5*dt*k1, CL, Vc, Q, Vp, r)
        k3 = two_comp_rhs(A + 0.5*dt*k2, CL, Vc, Q, Vp, r)
        k4 = two_comp_rhs(A + dt*k3, CL, Vc, Q, Vp, r)

        A = A + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

        A = torch.clamp(A, 0.0, 1e6)

    # Predictions for the 24-h period in question
    conc = []

    conc.append(
        (A[:,0] / Vc.squeeze(-1)).unsqueeze(-1))

    for t in range(T-1):

        r = rate_seq[:, t]

        k1 = two_comp_rhs(A, CL, Vc, Q, Vp, r)
        k2 = two_comp_rhs(A + 0.5*dt*k1, CL, Vc, Q, Vp, r)
        k3 = two_comp_rhs(A + 0.5*dt*k2, CL, Vc, Q, Vp, r)
        k4 = two_comp_rhs(A + dt*k3, CL, Vc, Q, Vp, r)

        A = A + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

        A = torch.clamp(A, 0.0, 1e6)

        conc.append(
            (A[:,0] / Vc.squeeze(-1)).unsqueeze(-1))

    conc = torch.stack(conc, dim=1)

    return conc

# Format the data
def build_sequences(df, seq_len=SEQ_LEN):
    sequences = []

    for ID, g in df.groupby("ID"):

        g = g.sort_values(["TIME"])

        # Split
        g_hist = g
        g_today = g

        obs_times = np.array(g_today.loc[g_today["FLAG"] == 1, "TIME"].iloc[:N_OBS]) # take the n obs two flagged values as incorporated concentrations

        obs_idx = np.round(obs_times / DT).astype(int)

        obs = []
        for t in obs_times:
            val = g_today.iloc[(g_today["TIME"] - t).abs().argsort()[:1]]["Y"].values[0]
            obs.append(val)

        c_obs_today = np.concatenate([obs_times, obs])

        seq_rate_today = g_today["RATE"].values[:seq_len].reshape(seq_len,1)
        seq_ipred_today = g_today["IPRED"].values[:seq_len].reshape(seq_len,1)

        clinical_covars = g_hist.iloc[-1][COVARIATES].values.astype(float)

        seq_dict = {
            "ID": ID,
            "c_obs": c_obs_today,
            "obs_values": np.array(obs),
            "obs_idx": obs_idx,
            "seq_ipred": seq_ipred_today,
            "seq_rate": seq_rate_today,
            "clinical": clinical_covars,
            "CL": g_hist.iloc[-1]["CL"],
            "Vc": g_hist.iloc[-1]["Vc"],
            "Q":  g_hist.iloc[-1]["Q"],
            "Vp": g_hist.iloc[-1]["Vp"]
        }

        sequences.append(seq_dict)

    return sequences

def sequences_to_dataset(sequences):
    ids, covars = [], []
    seq_ipred, seq_rate = [], []
    CL, Vc, Q, Vp = [], [], [], []
    c_obs = []
    obs_values = []
    obs_idx = []

    for s in sequences:
        ids.append(s["ID"])
        covars.append(s["clinical"])
        seq_ipred.append(s["seq_ipred"])
        seq_rate.append(s["seq_rate"])
        CL.append([s["CL"]])
        Vc.append([s["Vc"]])
        Q.append([s["Q"]])
        Vp.append([s["Vp"]])
        c_obs.append(s["c_obs"])
        obs_values.append(s["obs_values"])
        obs_idx.append(s["obs_idx"])

    dataset = TensorDataset(
        torch.from_numpy(np.array(covars)).float(),
        torch.from_numpy(np.array(c_obs)).float(),
        torch.from_numpy(np.array(seq_ipred)).float(),
        torch.from_numpy(np.array(seq_rate)).float(),
        torch.from_numpy(np.array(CL)).float(),
        torch.from_numpy(np.array(Vc)).float(),
        torch.from_numpy(np.array(Q)).float(),
        torch.from_numpy(np.array(Vp)).float(),
        torch.from_numpy(np.array(obs_values)).float(),
        torch.from_numpy(np.array(obs_idx, dtype=np.int64))  )

    return dataset, ids

# Model
class PKParameterNet(nn.Module):

    def __init__(self):
        super().__init__()

        input_dim = len(COVARIATES) + 2 * N_OBS + 1

        # Two hidden layers with 128 hidden neurons each
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Linear(128,4))

    def forward(self, covars, c_obs):
        c_obs = c_obs.view(c_obs.shape[0], -1)
        times = c_obs[:, :N_OBS]
        concs = c_obs[:, N_OBS:]
        times = times / 24.0
        last_c = concs[:, -1].unsqueeze(1)

        x = torch.cat([covars, times, concs, last_c], dim=1)

        theta_raw = self.net(x)

        CL = F.softplus(theta_raw[:,0:1]) + 1e-3
        Vc = F.softplus(theta_raw[:,1:2]) + 1e-3
        Q  = F.softplus(theta_raw[:,2:3]) + 1e-3
        Vp = F.softplus(theta_raw[:,3:4]) + 1e-3

        return CL, Vc, Q, Vp

# Load data, build datasets
df_train = pd.read_csv(TRAIN)
df_test  = pd.read_csv(TEST)

train_seqs = build_sequences(df_train, seq_len=SEQ_LEN)
test_seqs  = build_sequences(df_test, seq_len=SEQ_LEN)
print(f"Train sequences: {len(train_seqs)}  Test sequences: {len(test_seqs)}")

train_ds, train_ids = sequences_to_dataset(train_seqs)
test_ds, test_ids   = sequences_to_dataset(test_seqs)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# Normalization
all_covars = train_ds.tensors[0].numpy()
all_covars = np.stack(all_covars, axis=0)
cov_mean = all_covars.mean(axis=0)
cov_std  = all_covars.std(axis=0)
cov_std[cov_std == 0] = 1.0

cov_mean_t = torch.tensor(cov_mean, dtype=torch.float32, device=DEVICE)
cov_std_t  = torch.tensor(cov_std, dtype=torch.float32, device=DEVICE)

def normalize_covars_tensor(x_tensor):
    return (x_tensor - cov_mean_t.to(x_tensor.device)) / cov_std_t.to(x_tensor.device)

# Define model and loss
model = PKParameterNet().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)

# Training
MIN_IMPROVEMENT = 0.001 # stop if improvement in loss < 0.001
PATIENCE = 3 # tolerate 3 epochs of no improvement

best_loss = float("inf")
no_improve_epochs = 0

# Learning rate scheduler by Adaptive Plateau Reduction
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    opt,
    mode='min',
    factor=0.5, # halve the LR
    patience=2, # wait 2 epochs of no improvement
    threshold=0.001)#, # minimal change to count as improvement
    #verbose=True)

print("Starting training on", DEVICE)

best_loss = float("inf")
best_model_state = None
no_improve_epochs = 0

TRACK_IDS = [15, 40, 70, 90]

examples = {}
curve_history = {}
param_history = {id_: [] for id_ in TRACK_IDS}

# Track the training of four IDs by plotting the result after each epoch
for track_id in TRACK_IDS:

    idx = train_ids.index(track_id)

    example = train_ds[idx]

    examples[track_id] = {
        "covars": example[0].unsqueeze(0).to(DEVICE),
        "cobs": example[1].unsqueeze(0).to(DEVICE),
        "rate": example[3].unsqueeze(0).to(DEVICE),
        "true": example[2].squeeze(-1).cpu().numpy()}

    curve_history[track_id] = []

for ep in range(1, EPOCHS+1):

    model.train()
    total_loss = 0.0

    for covars, c_obs_today, ipred_seq_true, rate_seq, CL_true, Vc_true, Q_true, Vp_true, obs_values, obs_idx in train_loader:

        covars = covars.to(DEVICE) # Covariates
        c_obs_today = c_obs_today.to(DEVICE)  # Measured concentrations
        ipred_seq_true = ipred_seq_true.to(DEVICE) # True concentration curve (IPRED) used for training, but not as input
        rate_seq = rate_seq.to(DEVICE) # infusion rate
        CL_true = CL_true.to(DEVICE)
        Vc_true = Vc_true.to(DEVICE)
        Q_true = Q_true.to(DEVICE)
        Vp_true = Vp_true.to(DEVICE)
        obs_idx = obs_idx.to(DEVICE).long()

        # Reset the gradients to 0
        opt.zero_grad()

        covars_norm = normalize_covars_tensor(covars)

        # NN predicts PK parameters
        CL_pred, Vc_pred, Q_pred, Vp_pred = model(covars_norm, c_obs_today)

        # Primary PK parameter loss
        theta_loss = (
            log_mse(CL_pred, CL_true) +
            log_mse(Vc_pred, Vc_true) +
            log_mse(Q_pred, Q_true) +
            log_mse(Vp_pred, Vp_true))/4

        # simulate ODE
        C_phys_batch = simulate_two_compartment_seq_with_rate(
            CL_pred,
            Vc_pred,
            Q_pred,
            Vp_pred,
            rate_seq[:,:,0],
            DT,
            n_burn_days=5)

        # Concentration curve loss
        data_loss = pk_loss(C_phys_batch, ipred_seq_true, DT)
        
        # Observation loss
        obs_loss_val = obs_loss(C_phys_batch, obs_values, obs_idx)

        # Scaling of losses
        theta_norm = theta_loss #/ (theta_scale + 1e-6)
        data_norm  = data_loss  #/ (data_scale  + 1e-6)
        obs_norm = obs_loss_val  #/ (obs_scale  + 1e-6)

        # Sum of the losses
        loss = W_THETA * theta_norm + W_DATA * data_norm #+ W_OBS * obs_norm

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        total_loss += loss.item() * covars.shape[0]

        alpha = 0.99

        #theta_scale = alpha * theta_scale + (1-alpha) * theta_loss.item()
        #data_scale  = alpha * data_scale  + (1-alpha) * data_loss.item()
        #obs_scale  = alpha * obs_scale  + (1-alpha) * obs_loss_val.item()

    avg_loss = total_loss / len(train_ds)

    #print(f"Epoch {ep} | Loss {avg_loss:.4f}")

    # Scheduler step (based on training loss)
    scheduler.step(avg_loss)

    print(f"Epoch {ep} | Avg {avg_loss:.4f} | Theta {theta_loss.item():.4f} | Data {data_loss.item():.4f}")

    # Number of epochs - early stopping
    if best_loss - avg_loss >= MIN_IMPROVEMENT:
        best_loss = avg_loss
        no_improve_epochs = 0

        best_model_state = copy.deepcopy(model.state_dict())

    else:
        no_improve_epochs += 1
        print(f"No significant improvement ({no_improve_epochs}/{PATIENCE})")

    if ep % 1 == 0:

        model.eval()

        with torch.no_grad():

            for track_id in TRACK_IDS:

                ex = examples[track_id]

                covars_norm = normalize_covars_tensor(ex["covars"])
    
                CL_p, Vc_p, Q_p, Vp_p = model(
                    covars_norm,
                    ex["cobs"])

                pred_curve = simulate_two_compartment_seq_with_rate(
                    CL_p,
                    Vc_p,
                    Q_p,
                    Vp_p,
                    ex["rate"][:,:,0],
                    DT,
                    n_burn_days=5)

                pred_curve = (
                    pred_curve
                    .squeeze()
                    .cpu()
                    .numpy())

                param_history[track_id].append({
                    "CL": CL_p.item(),
                    "Vc": Vc_p.item(),
                    "Q":  Q_p.item(),
                    "Vp": Vp_p.item()
                })

                curve_history[track_id].append(pred_curve.copy())

        model.train()

    if no_improve_epochs >= PATIENCE:
        print(f"\nEarly stopping at epoch {ep}!")
        break

if best_model_state is not None:
    model.load_state_dict(best_model_state)

epochs_saved = list(range(1, ep + 1, 1))

# Plot the tracked training
fig, axes = plt.subplots(
    nrows=2,
    ncols=2,
    figsize=(14,10))

axes = axes.flatten()

for ax, track_id in zip(axes, TRACK_IDS):

    n_curves = len(curve_history[track_id])

    for i, curve in enumerate(curve_history[track_id]):

        epoch_num = (i + 1) * 1

        ax.plot(
            np.arange(len(curve)) * DT,
            curve,
            alpha=0.4,
            label=f"E{epoch_num}")

    ax.plot(
        np.arange(len(examples[track_id]["true"])) * DT,
        examples[track_id]["true"],
        linewidth=3,
        color="black",
        label="True")

    ax.set_title(f"ID {track_id}")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Concentration (mg/L)")

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=6)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    "SMINN_10_training.jpg",
    dpi=600,
    bbox_inches="tight")

plt.close()

# Testing on test set
model.eval()
results = []
ipred_rows = []
seq_ptr = 0

with torch.no_grad():
    for batch in test_loader:
        (covars_batch,
         c_obs_batch,
         ipred_batch_true,
         rate_batch,
         CL_true_batch,
         Vc_true_batch,
         Q_true_batch,
         Vp_true_batch,
         obs_values_batch,
         obs_idx_batch
        ) = batch

        covars_batch = covars_batch.to(DEVICE)
        ipred_batch_true = ipred_batch_true.to(DEVICE)
        rate_batch = rate_batch.to(DEVICE)
        c_obs_batch = c_obs_batch.to(DEVICE)


        batch_size = covars_batch.shape[0]

        covars_norm = normalize_covars_tensor(covars_batch)

        CL_pred, Vc_pred, Q_pred, Vp_pred = model(covars_norm, c_obs_batch)


        # ODE simulation
        cphys_batch = simulate_two_compartment_seq_with_rate(
            CL_pred,
            Vc_pred,
            Q_pred,
            Vp_pred,
            rate_batch[:,:,0],
            DT,
            n_burn_days=5)

        cphys_batch = cphys_batch.cpu().numpy()
        # Save primary PK parameters
        CL_np = CL_pred.cpu().numpy().flatten()
        Vc_np = Vc_pred.cpu().numpy().flatten()
        Q_np  = Q_pred.cpu().numpy().flatten()
        Vp_np = Vp_pred.cpu().numpy().flatten()

        batch_ids = test_ids[seq_ptr : seq_ptr + batch_size]

        for i in range(batch_size):
            results.append({
                "ID": batch_ids[i],
                "CL_pred": float(CL_np[i]),
                "Vc_pred": float(Vc_np[i]),
                "Q_pred": float(Q_np[i]),
                "Vp_pred": float(Vp_np[i])
            })

        # Save IPRED sequences
        ipred_np_pred = cphys_batch.squeeze(-1)
        ipred_np_true = ipred_batch_true.cpu().numpy().squeeze(-1)

        time_vec = np.arange(0, SEQ_LEN) * DT

        for bi in range(batch_size):

            ID = batch_ids[bi]

            CL_i = float(CL_np[bi])
            Vc_i = float(Vc_np[bi])
            Q_i  = float(Q_np[bi])
            Vp_i = float(Vp_np[bi])

            for ti in range(SEQ_LEN):

                ipred_rows.append({
                    "ID": ID,
                    "TIME": float(time_vec[ti]),
                    "IPRED_TRUE": float(ipred_np_true[bi, ti]),
                    "C_PHYS": float(ipred_np_pred[bi, ti]),
                    "CL_pred": CL_i,
                    "Vc_pred": Vc_i,
                    "Q_pred": Q_i,
                    "Vp_pred": Vp_i
                })

        seq_ptr += batch_size

# Save results
pd.DataFrame(ipred_rows).to_csv("SMINN_10.csv", index=False)
print("Saved predictions to CSVs.")

# Calculate rRMSE for the concentration curves
all_pred = np.array([r["C_PHYS"] for r in ipred_rows])
all_true = np.array([r["IPRED_TRUE"] for r in ipred_rows])
def rRMSE_func(true_vals, pred_vals):
    rmse = np.sqrt(np.mean((true_vals - pred_vals)**2))
    mean_true = np.mean(true_vals)
    return rmse / mean_true if mean_true != 0 else np.nan

global_rRMSE = rRMSE_func(all_true, all_pred) * 100.0
print(f"Test set : Global rRMSE (%) = {global_rRMSE:.3f}")

result_df = pd.DataFrame(ipred_rows)
idx = result_df.groupby('ID')['TIME'].transform(max)==result_df['TIME']
cmin_pred = result_df[idx]['C_PHYS']
cmin_true = result_df[idx]['IPRED_TRUE']

cmin_rRMSE = rRMSE_func(cmin_true, cmin_pred) * 100.0
print(f"Test Cmin rRMSE (%) = {cmin_rRMSE:.3f}")

idx_cmax = result_df.groupby('ID')['IPRED_TRUE'].transform(max)==result_df['IPRED_TRUE']
cmax_pred = result_df[idx_cmax]['C_PHYS']
cmax_true = result_df[idx_cmax]['IPRED_TRUE']

cmax_rRMSE = rRMSE_func(cmax_true, cmax_pred) * 100.0
print(f"Test Cmax rRMSE (%) = {cmax_rRMSE:.3f}")
