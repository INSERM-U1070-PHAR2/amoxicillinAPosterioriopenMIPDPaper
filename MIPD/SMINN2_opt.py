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
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.model_selection import KFold
from itertools import product
import copy
from sklearn.model_selection import GroupKFold

seed = 1991 # for reproductibility
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Hyperparameters
DEVICE = torch.device("cpu")

ROOT = Path(__file__).resolve().parents[2]

TRAIN =(ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/AMOX_TRAIN_inter_SMINN.csv")
TEST  = (ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/AMOX_VALID_inter_SMINN.csv")

SEQ_LEN = 96
DT = 0.25
EPOCHS = 200
BATCH_SIZE = 32
HIST_LEN = 2
N_OBS = 2
W_THETA = 1.0
W_DATA = 1.0
W_OBS = 1.0

# Scaling for the different losses so they have the same magnitude
theta_scale = 1.0
data_scale = 1.0
obs_scale = 1.0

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

    obs_idx = obs_idx.long()

    pred_obs = torch.gather(
        pred_seq,
        dim=1,
        index=obs_idx)

    obs_values = torch.clamp(obs_values, min=1e-6)
    pred_obs   = torch.clamp(pred_obs, min=1e-6)

    return torch.mean(
        (torch.log(pred_obs) - torch.log(obs_values))**2)

# Loss for primary PK parameters
def log_rmse(pred, true, eps=1e-6):
    return torch.sqrt(torch.mean((torch.log(pred + eps) - torch.log(true + eps))**2))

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

# Load data, build datasets
df_train = pd.read_csv(TRAIN)
df_test  = pd.read_csv(TEST)

train_seqs = build_sequences(df_train, seq_len=SEQ_LEN)
test_seqs  = build_sequences(df_test, seq_len=SEQ_LEN)
print(f"Train sequences: {len(train_seqs)}  Test sequences: {len(test_seqs)}")

train_ds, train_ids = sequences_to_dataset(train_seqs)
test_ds, test_ids   = sequences_to_dataset(test_seqs)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# Normalization
all_covars = train_ds.tensors[0].numpy()
all_covars = np.stack(all_covars, axis=0)

def compute_normalization_stats(dataset, indices):

    covars = dataset.tensors[0][indices].numpy()

    cov_mean = covars.mean(axis=0)
    cov_std = covars.std(axis=0)

    cov_std[cov_std == 0] = 1.0

    cov_mean_t = torch.tensor(
        cov_mean,
        dtype=torch.float32,
        device=DEVICE)

    cov_std_t = torch.tensor(
        cov_std,
        dtype=torch.float32,
        device=DEVICE)

    return cov_mean_t, cov_std_t

def normalize_covars_tensor(x_tensor, cov_mean_t, cov_std_t):

    return (
        (x_tensor - cov_mean_t.to(x_tensor.device))
        / cov_std_t.to(x_tensor.device))

# Model
class PKParameterNet(nn.Module):

    def __init__(self, hidden1, hidden2):

        super().__init__()

        input_dim = len(COVARIATES) + 2 * N_OBS + 1

        self.net = nn.Sequential(

            nn.Linear(input_dim, hidden1),
            nn.ReLU(),

            nn.Linear(hidden1, hidden2),
            nn.ReLU(),

            nn.Linear(hidden2, 4))

    def forward(self, covars, c_obs):

        c_obs = c_obs.view(c_obs.shape[0], -1)

        times = c_obs[:, :N_OBS]
        concs = c_obs[:, N_OBS:]

        times = times / 24.0

        last_c = concs[:, -1].unsqueeze(1)

        x = torch.cat(
            [covars, times, concs, last_c],
            dim=1)

        theta_raw = self.net(x)

        CL = F.softplus(theta_raw[:, 0:1]) + 1e-3
        Vc = F.softplus(theta_raw[:, 1:2]) + 1e-3
        Q  = F.softplus(theta_raw[:, 2:3]) + 1e-3
        Vp = F.softplus(theta_raw[:, 3:4]) + 1e-3

        return CL, Vc, Q, Vp
# Training
MIN_IMPROVEMENT = 0.001 # stop if improvement in loss < 0.001
PATIENCE = 3 # tolerate 3 epochs of no improvement

best_loss = float("inf")
no_improve_epochs = 0

print("Starting training on", DEVICE)

best_loss = float("inf")
best_model_state = None
no_improve_epochs = 0

def train_epoch(
    model,
    loader,
    optimizer,
    cov_mean_t,
    cov_std_t,
    w_theta,
    w_data,
    w_obs
):

    model.train()

    total_loss = 0.0

    theta_scale = 1.0
    data_scale = 1.0
    obs_scale = 1.0

    alpha = 0.99

    for (
        covars,
        c_obs,
        ipred_seq_true,
        rate_seq,
        CL_true,
        Vc_true,
        Q_true,
        Vp_true,
        obs_values,
        obs_idx
    ) in loader:

        covars = covars.to(DEVICE)
        c_obs = c_obs.to(DEVICE)

        ipred_seq_true = ipred_seq_true.to(DEVICE)
        rate_seq = rate_seq.to(DEVICE)

        CL_true = CL_true.to(DEVICE)
        Vc_true = Vc_true.to(DEVICE)
        Q_true = Q_true.to(DEVICE)
        Vp_true = Vp_true.to(DEVICE)

        obs_values = obs_values.to(DEVICE)
        obs_idx = obs_idx.to(DEVICE)

        optimizer.zero_grad()

        covars_norm = normalize_covars_tensor(
            covars,
            cov_mean_t,
            cov_std_t)

        CL_pred, Vc_pred, Q_pred, Vp_pred = model(
            covars_norm,
            c_obs)

        theta_loss = (
            log_rmse(CL_pred, CL_true)
            + log_rmse(Vc_pred, Vc_true)
            + log_rmse(Q_pred, Q_true)
            + log_rmse(Vp_pred, Vp_true))

        C_phys_batch = simulate_two_compartment_seq_with_rate(
            CL_pred,
            Vc_pred,
            Q_pred,
            Vp_pred,
            rate_seq[:, :, 0],
            DT,
            n_burn_days=5)

        data_loss = pk_loss(
            C_phys_batch,
            ipred_seq_true,
            DT)

        obs_loss_val = obs_loss(
            C_phys_batch,
            obs_values,
            obs_idx)

        theta_scale = (
            alpha * theta_scale
            + (1 - alpha) * theta_loss.item())

        data_scale = (
            alpha * data_scale
            + (1 - alpha) * data_loss.item())

        obs_scale = (
            alpha * obs_scale
            + (1 - alpha) * obs_loss_val.item())

        theta_norm = theta_loss / (theta_scale + 1e-6)
        data_norm = data_loss / (data_scale + 1e-6)
        obs_norm = obs_loss_val / (obs_scale + 1e-6)

        loss = (
            w_theta * theta_norm
            + w_data * data_norm
            + w_obs * obs_norm)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0)

        optimizer.step()

        total_loss += (
            loss.item() * covars.shape[0])

    return total_loss / len(loader.dataset)

def evaluate(
    model,
    loader,
    cov_mean_t,
    cov_std_t,
    w_theta,
    w_data,
    w_obs
):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for (
            covars,
            c_obs,
            ipred_seq_true,
            rate_seq,
            CL_true,
            Vc_true,
            Q_true,
            Vp_true,
            obs_values,
            obs_idx
        ) in loader:

            covars = covars.to(DEVICE)
            c_obs = c_obs.to(DEVICE)

            ipred_seq_true = ipred_seq_true.to(DEVICE)
            rate_seq = rate_seq.to(DEVICE)

            CL_true = CL_true.to(DEVICE)
            Vc_true = Vc_true.to(DEVICE)
            Q_true = Q_true.to(DEVICE)
            Vp_true = Vp_true.to(DEVICE)

            obs_values = obs_values.to(DEVICE)
            obs_idx = obs_idx.to(DEVICE)

            covars_norm = normalize_covars_tensor(
                covars,
                cov_mean_t,
                cov_std_t)

            CL_pred, Vc_pred, Q_pred, Vp_pred = model(
                covars_norm,
                c_obs)

            C_phys = simulate_two_compartment_seq_with_rate(
                CL_pred,
                Vc_pred,
                Q_pred,
                Vp_pred,
                rate_seq[:, :, 0],
                DT,
                n_burn_days=5)

            theta_loss = (
                log_rmse(CL_pred, CL_true)
                + log_rmse(Vc_pred, Vc_true)
                + log_rmse(Q_pred, Q_true)
                + log_rmse(Vp_pred, Vp_true))

            data_loss = pk_loss(
                C_phys,
                ipred_seq_true,
                DT)

            obs_loss_val = obs_loss(
                C_phys,
                obs_values,
                obs_idx)

            loss = (
                w_theta * theta_loss
                + w_data * data_loss
                + w_obs * obs_loss_val)

            total_loss += (
                loss.item() * covars.shape[0])

    return total_loss / len(loader.dataset)

# Cross validation (5-fold)

def cross_validate(dataset, ids, hyper):

    gkf = GroupKFold(n_splits=5)

    losses = []

    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(
            X=np.arange(len(dataset)),
            groups=ids)):

        print(f"\nFold {fold+1}")

        train_ds = Subset(dataset, train_idx)
        val_ds = Subset(dataset, val_idx)

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True)

        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False)

        cov_mean_t, cov_std_t = (
            compute_normalization_stats(
                dataset,
                train_idx))

        model = PKParameterNet(
            hyper["h"],
            hyper["h"]
        ).to(DEVICE)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=hyper["lr"])

        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=2))

        best_val_loss = float("inf")

        patience_counter = 0

        for ep in range(EPOCHS):

            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                cov_mean_t,
                cov_std_t,
                hyper["w_theta"],
                hyper["w_data"],
                hyper["w_obs"])

            val_loss = evaluate(
                model,
                val_loader,
                cov_mean_t,
                cov_std_t,
                hyper["w_theta"],
                hyper["w_data"],
                hyper["w_obs"])

            scheduler.step(val_loss)

            print(
                f"Epoch {ep+1} | "
                f"Train {train_loss:.4f} | "
                f"Val {val_loss:.4f}")

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                best_model_state = copy.deepcopy(
                    model.state_dict())

                patience_counter = 0

            else:

                patience_counter += 1

            if patience_counter >= 3:

                print("Early stopping")

                break

        losses.append(best_val_loss)

    return np.mean(losses)

# Hyperparameter search space
search_space = {
"lr":[0.01,0.005,0.001],
"h":[128,256,512],
"w_data":[1],
"w_theta":[1],
"w_obs": [1]
}

results = []

keys = search_space.keys()
values = search_space.values()

best_loss = float("inf")
best_params = None

for combo in product(*values):

    hyper = dict(zip(keys, combo))

    print("\nTesting:", hyper)

    cv_loss = cross_validate(
        train_ds,
        train_ids,
        hyper)

    print("CV loss:", cv_loss)

    # Store results
    results.append({

        "lr": hyper["lr"],
        "hidden": hyper["h"],

        "w_data": hyper["w_data"],
        "w_theta": hyper["w_theta"],
        "w_obs": hyper["w_obs"],

        "cv_rRMSE": cv_loss
    })

    # Track best model
    if cv_loss < best_loss:

        best_loss = cv_loss
        best_params = hyper

# Convert to dataframe
results_df = pd.DataFrame(results)

# Sort by performance
results_df = results_df.sort_values(
    "cv_rRMSE")

# Export to csv
results_df.to_csv(
    "SMINN2_tuning_1.csv",
    index=False)

print("\nBEST PARAMS")
print(best_params)

print("\nBEST LOSS")
print(best_loss)