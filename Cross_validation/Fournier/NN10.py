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
import joblib
from sklearn.metrics import make_scorer
from pathlib import Path
from sklearn.compose import TransformedTargetRegressor

seed = 1993

import random
import numpy as np
import tensorflow as tf

random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

# Use log mean squared error as loss
def relative_rmse_loss(y_true, y_pred):
    eps = 1e-8
    
    y_true = tf.clip_by_value(y_true, eps, np.inf)
    y_pred = tf.clip_by_value(y_pred, eps, np.inf)
    
    log_true = tf.math.log(y_true)
    log_pred = tf.math.log(y_pred)
    
    rmse = tf.sqrt(
        tf.reduce_mean(tf.square(log_pred - log_true), axis=0))
    
    return tf.reduce_mean(rmse)

# Define model
def build_model(n_hidden=2, n_neurons=128, learning_rate=0.01, dropout=0.1):
    model = Sequential()
    model.add(Dense(n_neurons, activation="relu", input_shape=(30,)))

    for _ in range(n_hidden - 1):
        model.add(Dense(n_neurons, activation="relu"))
        if dropout > 0:
            model.add(Dropout(dropout))

    model.add(Dense(3, activation="softplus"))

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=relative_rmse_loss)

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

ROOT = Path(__file__).resolve().parents[3]

train = pd.read_csv(ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/NN_train.csv")
test = pd.read_csv(ROOT / "amoxicillinAPosterioriopenMIPDPaper/Data/NN_valid.csv")
train = train.query('MODEL_COHORT != "FOURNIER"')
test = test.query('MODEL_COHORT == "FOURNIER"')

predictors = ["CREAT", "WT", "SEX", "AGE", "OBESE", "ICU", "BURN",
              "DOSE_ADM", "INF", "DUR", 
              "CMIN_YEST1", "CMIN_YEST2", "CMIN_YEST3", "CMIN_YEST4", "CMIN_YEST5", "CMIN_YEST6","CMIN_YEST7", "CMIN_YEST8", "CMIN_YEST9", "CMIN_YEST10", 
              "TAD1", "TAD2", "TAD3", "TAD4", "TAD2", "TAD6","TAD7", "TAD8", "TAD9", "TAD10"]
targets = ["CMIN_IND", "CMAX", "AUC"]

X_train = train[predictors].values
y_train = train[targets].values
X_test = test[predictors].values
test_IDs = test["ID"]

# Define relative RMSE for hyperparameter tuning
def relative_rmse_sklearn(y_true, y_pred):
    rmse = np.sqrt(
        np.mean((y_pred - y_true) ** 2, axis=0))
    mean_true = np.mean(
        np.abs(y_true), axis=0) + 1e-6
    return np.mean(rmse / mean_true)

rrmse_scorer = make_scorer(
    relative_rmse_sklearn,
    greater_is_better=False)

pipe = Pipeline([ 
    ("scaler", StandardScaler()), 
    ("nn", keras_reg) 
])


# Train the model
pipe.fit(X_train, y_train)

# Make predictions for test data
test_pred = pipe.predict(X_test)

per_target_rrmse = np.sqrt(
    np.mean((test_pred - test[targets].values) ** 2, axis=0)
) / np.mean(np.abs(test[targets].values), axis=0)

for name, val in zip(targets, per_target_rrmse):
    print(f"{name}: rRMSE = {val:.3f}")

test_pred_df = pd.DataFrame({
    "ID": test_IDs,
    "pred_CMIN_IND": test_pred[:, 0],
    "pred_CMAX_IND": test_pred[:, 1],
    "pred_AUC_IND": test_pred[:, 2]
})

# Export to csv
test_pred_df.to_csv("NN_predictions_10.csv", index=False)
