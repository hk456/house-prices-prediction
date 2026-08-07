# src/tune_ensembles.py
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.ensemble import VotingRegressor, StackingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import pandas as pd


def tune_voting_weights(base_models, X_train, y_train, cv=5):
    """Tune weights for a Voting Regressor ensemble."""
    voting = VotingRegressor(base_models)

    n_models = len(base_models)
    param_grid = {
        'weights': [
            [1] * n_models,
            [2, 1, 1, 1] if n_models >= 4 else None,
            [1, 2, 1, 1] if n_models >= 4 else None,
            [1, 1, 2, 1] if n_models >= 4 else None,
            [2, 2, 1, 1] if n_models >= 4 else None,
            [3, 2, 1, 1] if n_models >= 4 else None,
        ]
    }

    # Filter out None values
    param_grid['weights'] = [w for w in param_grid['weights'] if w is not None]

    search = GridSearchCV(
        voting,
        param_grid,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1
    )

    search.fit(X_train, y_train)
    print(f"Best weights: {search.best_params_['weights']}")
    print(f"Best CV RMSE: {-search.best_score_:.4f}")

    return search.best_estimator_


def tune_stacking_final_estimator(base_models, X_train, y_train, cv=5):
    """Tune the final estimator for a Stacking Regressor ensemble."""
    final_estimators = {
        'Ridge': Ridge(random_state=42),
        'Lasso': Lasso(random_state=42),
        'ElasticNet': ElasticNet(random_state=42),
        'RandomForest': RandomForestRegressor(random_state=42, n_jobs=-1),
        'XGBoost': XGBRegressor(random_state=42, n_jobs=-1, eval_metric='rmse')
    }

    results = []

    for name, estimator in final_estimators.items():
        stacking = StackingRegressor(
            estimators=base_models,
            final_estimator=estimator,
            cv=cv
        )

        scores = cross_val_score(
            stacking, X_train, y_train,
            cv=3,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1
        )

        mean_rmse = -scores.mean()
        results.append({'Final Estimator': name, 'RMSE': mean_rmse})
        print(f"  {name}: RMSE = {mean_rmse:.4f}")

    best_name = min(results, key=lambda x: x['RMSE'])['Final Estimator']
    print(f"\n✅ Best final estimator: {best_name}")

    return best_name, final_estimators[best_name]


def tune_ensemble_models(tuned_models, X_train, y_train, cv=5):
    """Tune both Voting and Stacking ensembles."""
    base_models = [(name, model) for name, model in tuned_models.items()]

    print("=" * 60)
    print("Tuning Ensemble Models")
    print("=" * 60)

    # 1. Tune Voting weights
    print("\n1/2 Tuning Voting Regressor weights...")
    best_voting = tune_voting_weights(base_models, X_train, y_train, cv)

    # 2. Tune Stacking final estimator
    print("\n2/2 Tuning Stacking Regressor final estimator...")
    best_final_name, best_final_estimator = tune_stacking_final_estimator(
        base_models, X_train, y_train, cv
    )

    best_stacking = StackingRegressor(
        estimators=base_models,
        final_estimator=best_final_estimator,
        cv=cv
    )
    best_stacking.fit(X_train, y_train)

    return {
        'Voting': best_voting,
        'Stacking': best_stacking
    }