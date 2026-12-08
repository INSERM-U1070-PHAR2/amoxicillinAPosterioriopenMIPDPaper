import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, RegressorMixin
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from scikeras.wrappers import KerasRegressor
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from scikeras.wrappers import KerasRegressor
import torch
import random
from sklearn.metrics import make_scorer
from pathlib import Path
from sklearn.compose import TransformedTargetRegressor

seed = 1991 # for reproductibility
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# Use log MSE as loss
def log_mse_loss(y_true, y_pred):
    eps = 1e-6

    # avoid log(0)
    y_true = tf.clip_by_value(y_true, eps, np.inf)
    y_pred = tf.clip_by_value(y_pred, eps, np.inf)

    log_true = tf.math.log(y_true)
    log_pred = tf.math.log(y_pred)

    return tf.reduce_mean(
        tf.square(log_pred - log_true))

# Metric for tuning
def log_mse_sklearn(y_true, y_pred):

    eps = 1e-8

    y_true = np.clip(y_true, eps, None)
    y_pred = np.clip(y_pred, eps, None)

    log_true = np.log(y_true)
    log_pred = np.log(y_pred)

    return np.mean((log_pred - log_true) ** 2)

log_mse_scorer = make_scorer(
    log_mse_sklearn,
    greater_is_better=False)

# Define model
def build_model(n_hidden=3, n_neurons=256, learning_rate=0.0005, dropout=0.0):
    model = Sequential()
    model.add(Dense(n_neurons, activation="relu", input_shape=(30,)))

    if dropout > 0:
        model.add(Dropout(dropout))

    # Hidden layers
    for _ in range(n_hidden - 1):
        model.add(
            Dense(
                n_neurons,
                activation="relu"
            )
        )
        if dropout > 0:
            model.add(Dropout(dropout))
    # Output layer
    model.add(Dense(3, activation="softplus"))

    # Adam optimizer
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=log_mse_loss)

    return model

# Stop in no decrease in loss function for three successive iterations
early_stop = EarlyStopping(
    monitor="val_loss",
    min_delta=0.001,
    patience=3,
    restore_best_weights=True,
    verbose=1)

keras_reg = KerasRegressor(
    model=build_model,
    verbose=0,
    epochs=200,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop])

ROOT = Path(__file__).resolve().parents[2]

train = pd.read_csv(ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/NN_train.csv")
test = pd.read_csv(ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/NN_valid.csv")

predictors = ["CREAT", "WT", "SEX", "AGE", "OBESE", "ICU", "BURN",
              "DOSE_ADM", "INF", "DUR", 
              "CMIN_YEST1", "CMIN_YEST2", "CMIN_YEST3", "CMIN_YEST4", "CMIN_YEST5", "CMIN_YEST6","CMIN_YEST7", "CMIN_YEST8", "CMIN_YEST9", "CMIN_YEST10", 
              "TAD1", "TAD2", "TAD3", "TAD4", "TAD2", "TAD6","TAD7", "TAD8", "TAD9", "TAD10"]
targets = ["CMIN_IND", "CMAX", "AUC"]

X_train = train[predictors].values
y_train = train[targets].values
X_test = test[predictors].values
test_IDs = test["ID"]

pipe = Pipeline([ 
    ("scaler", StandardScaler()), 
    ("nn", keras_reg) 
])

# Hyperparameter tuning grid
param_grid = { 
    "nn__model__n_hidden": [1, 2, 3], 
    "nn__model__n_neurons": [128, 256, 512, 1024,2048], 
    "nn__model__learning_rate": [0.001, 0.005, 0.01], 
    "nn__batch_size": [32],
    "nn__model__dropout": [0, 0.1, 0.2, 0.3],
}

# 5-fold cross validation
cv = KFold(n_splits=5, shuffle=True, random_state=1991)

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    cv=cv,
    scoring=log_mse_scorer,
    verbose=2,
    n_jobs=-1,
    return_train_score=True)

grid.fit(X_train, y_train)

print("\nBest hyperparameters:")
print(grid.best_params_)

print("\nBest CV log-MSE:")
print(grid.best_score_)

# Export tuning results
cv_results = pd.DataFrame(grid.cv_results_)

cv_results.to_csv(
    ROOT / "Amoxicillin/a_posteriori/MIPD/NN10_tuning.csv",
    index=False)

print("\nTuning results exported.")
