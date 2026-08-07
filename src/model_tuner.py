# src/model_tuner.py
# Tunes the obtained models

from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import numpy as np

def tune_ridge(X_train, y_train, n_iter=20, cv=5):
    """Tune Ridge regression alpha."""
    param_grid = {'alpha': np.logspace(-4, 4, 50)}

    search = RandomizedSearchCV(
        Ridge(random_state=42),
        param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42
    )

    search.fit(X_train, y_train)
    print(f"Best Ridge alpha: {search.best_params_['alpha']:.4f}")
    print(f"Best RMSE: {search.best_score_:.4f}")
    return search.best_estimator_

def tune_lasso(X_train, y_train, n_iter=20, cv=5):
    """Tune Lasso regression alpha."""
    param_grid = {'alpha': np.logspace(-4, 4, 50)}

    search = RandomizedSearchCV(
        Lasso(random_state=42, max_iter=10000),
        param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42
    )

    search.fit(X_train, y_train)
    print(f"Best Lasso alpha: {search.best_params_['alpha']:.4f}")
    print(f"Best RMSE: {search.best_score_:.4f}")
    return search.best_estimator_

def tune_elasticnet(X_train, y_train, n_iter=20, cv=5):
    """Tune ElasticNet alpha and l1 ratio."""
    param_grid = {
        'alpha': np.logspace(-4, 4, 50),
        'l1_ratio': np.linspace(0.1, 1, 20)
    }

    search = RandomizedSearchCV(
        ElasticNet(random_state=42, max_iter=10000),
        param_grid,
        n_iter=n_iter,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42
    )

    search.fit(X_train, y_train)
    print(f"Best ElasticNet alpha: {search.best_params_['alpha']:.4f}")
    print(f"Best ElasticNet l1_ratio: {search.best_params_['l1_ratio']:.4f}")
    print(f"Best RMSE: {search.best_score_:.4f}")
    return search.best_estimator_

def tune_random_forest(X_train, y_train, n_iter=20, cv=5):
    """Tune Random Forest regression hyperparameters."""
    param_grid = {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None],
    }

    search = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42
    )

    search.fit(X_train, y_train)
    print(f"Best Random Forest params: {search.best_params_}")
    print(f"Best RMSE: {search.best_score_:.4f}")
    return search.best_estimator_

def tune_xgboost(X_train, y_train, n_iter=20, cv=5):
    """Tune XGBoost regression hyperparameters."""
    param_grid = {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    }

    search = RandomizedSearchCV(
        XGBRegressor(random_state=42, n_jobs=-1, eval_metric='rmse'),
        param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42
    )

    search.fit(X_train, y_train)
    print(f"Best XGBoost params: {search.best_params_}")
    print(f"Best RMSE: {search.best_score_:.4f}")
    return search.best_estimator_

def tune_lightgbm(X_train, y_train, n_iter=20, cv=5):
    """Tune LightGBM regression hyperparameters."""
    param_grid = {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'num_leaves': [20, 30, 40, 50],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    }

    search = RandomizedSearchCV(
        LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
        param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42
    )

    search.fit(X_train, y_train)
    print(f"Best LightGBM params: {search.best_params_}")
    print(f"Best RMSE: {search.best_score_:.4f}")
    return search.best_estimator_

def tune_catboost(X_train, y_train, n_iter=20, cv=5):
    """Tune CatBoost hyperparameters."""
    param_grid = {
        'depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'iterations': [100, 200, 300, 400, 500],
        'l2_leaf_reg': [1, 3, 5, 7],
    }

    search = RandomizedSearchCV(
        CatBoostRegressor(random_state=42, verbose=False),
        param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42
    )

    search.fit(X_train, y_train)
    print(f"Best CatBoost params: {search.best_params_}")
    print(f"Best RMSE: {search.best_score_:.4f}")
    return search.best_estimator_

def tune_all_models(X_train, y_train, n_iter=20, cv=5):
    """Tune all applicable models and return them in a dictionary."""
    print("=" * 60)
    print("Tuning Models (RandomizedSearchCV)")
    print("=" * 60)

    tuned_models = {}

    print("\n1/7 Tuning Ridge...")
    tuned_models['Ridge'] = tune_ridge(X_train, y_train, n_iter, cv)

    print("\n2/7 Tuning Lasso...")
    tuned_models['Lasso'] = tune_lasso(X_train, y_train, n_iter, cv)

    print("\n3/7 Tuning ElasticNet...")
    tuned_models['ElasticNet'] = tune_elasticnet(X_train, y_train, n_iter, cv)

    print("\n4/7 Tuning Random Forest...")
    tuned_models['Random Forest'] = tune_random_forest(X_train, y_train, n_iter, cv)

    print("\n5/7 Tuning XGBoost...")
    tuned_models['XGBoost'] = tune_xgboost(X_train, y_train, n_iter, cv)

    print("\n6/7 Tuning LightGBM...")
    tuned_models['LightGBM'] = tune_lightgbm(X_train, y_train, n_iter, cv)

    print("\n7/7 Tuning CatBoost...")
    tuned_models['CatBoost'] = tune_catboost(X_train, y_train, n_iter, cv)

    print("\n" + "=" * 60)
    print("Tuning Complete!")
    print("=" * 60)

    return tuned_models