import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# Best hyperparameters from notebook 04 tuning
DEFAULT_XGB_PARAMS = {
    'n_estimators':      500,
    'learning_rate':     0.05,
    'max_depth':         5,
    'subsample':         0.8,
    'colsample_bytree':  0.8,
    'min_child_weight':  5,
    'random_state':      42,
    'n_jobs':            -1,
    'verbosity':         0,
    'early_stopping_rounds': 30,
}


def evaluate(name: str, y_true, y_pred) -> dict:
    """Compute and print RMSE, MAE, R² for a split."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"  {name:20s} → RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}")
    return {'split': name, 'RMSE': round(rmse, 4), 'MAE': round(mae, 4), 'R2': round(r2, 4)}


def train_xgb(X_train, y_train, X_val, y_val, params: dict | None = None) -> xgb.XGBRegressor:
    """
    Train XGBoost with early stopping on val set.
    Uses DEFAULT_XGB_PARAMS unless overridden via params dict.
    """
    cfg = {**DEFAULT_XGB_PARAMS, **(params or {})}
    model = xgb.XGBRegressor(**cfg)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    print(f"XGBoost trained. Best iteration: {model.best_iteration}")
    return model


def get_feature_importance(model: xgb.XGBRegressor,
                            feature_names: list) -> pd.Series:
    """Return feature importance as a sorted Series."""
    return (
        pd.Series(model.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
    )


def save_model(model, path: str):
    """Save model to disk with joblib."""
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(path: str):
    """Load model from disk."""
    model = joblib.load(path)
    print(f"Model loaded ← {path}")
    return model


def predict(model: xgb.XGBRegressor, X) -> np.ndarray:
    """Run inference. Clips predictions to valid solar energy range [0, 35]."""
    preds = model.predict(X)
    return np.clip(preds, 0, 35)