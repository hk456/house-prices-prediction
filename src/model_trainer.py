# src/model_trainer.py
# Train models

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

def get_models():
    """
    Returns a dictionary of default regression models.
    :return: Models dictionary
    """
    return {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(random_state=42),
        'Lasso': Lasso(random_state=42),
        'ElasticNet': ElasticNet(random_state=42),
        'Random Forest': RandomForestRegressor(random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(random_state=42, n_jobs=-1, eval_metric='rmse'),
        'LightGBM': LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
        'CatBoost': CatBoostRegressor(random_state=42, verbose=False)
    }

def train_model(X_train, y_train, model):
    """Train a single model on the given data."""
    model.fit(X_train, y_train)
    return model

def train_models(X_train, y_train, models):
    """Train multiple models on the given data and return them."""
    if models is None:
        models = get_models()

    trained_models = {}
    for model_name, model in models.items():
        print(f'Training {model_name}')
        trained_models[model_name] = train_model(X_train, y_train, model)

    return trained_models

