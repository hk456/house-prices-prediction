# src/model_ensemble.py
# Ensemble models or smth

from sklearn.ensemble import VotingRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
import pandas as pd
import numpy as np

def create_voting_ensemble(tuned_models, weights=None):
    """
    Create voting regressor ensemble from tuned models.

    :param tuned_models: dictionary of format: {'name': tuned_model}
    :param weights: List of weights of each model (optional)
    :return: Voting regressor ensemble
    """

    estimators = [(name, model) for name, model in tuned_models.items()]

    if weights is None:
        # Default: equal weights
        weights = [1] * len(estimators)

    return VotingRegressor(estimators=estimators, weights=weights)

def create_stacking_ensemble(tuned_models, final_estimator=None, cv=5):
    """
    Create a stacking regressor ensemble from tuned models.
    :param tuned_models: dictionary of {'name': tuned_model}
    :param final_estimator: meta-model (default: Ridge)
    :param cv: Number of cross-validation folds (default: 5)
    :return: Stacking regressor ensemble
    """

    if final_estimator is None:
        final_estimator = Ridge(random_state=42)

    estimators = [(name, model) for name, model in tuned_models.items()]

    return StackingRegressor(estimators=estimators, final_estimator=final_estimator, cv=cv)

def train_ensembles(tuned_models, X_train, y_train):
    """
    Train voting and stacking ensembles from tuned models.
    :param tuned_models: dictionary of {'name': tuned_model}
    :param X_train: training data
    :param y_train: target feature
    :return: Dictionary of trained ensemble models
    """

    print("=" * 60)
    print("Training Ensembles...")
    print("=" * 60)

    ensembles = {}

    # 1. Voting ensemble
    print("\n1/2 Training Voting Ensemble...")
    voting = create_voting_ensemble(tuned_models)
    voting.fit(X_train, y_train)
    ensembles['voting'] = voting
    print("    Voting Ensemble Trained!")

    print("\n2/2 Training Stacking Ensemble...")
    stacking = create_stacking_ensemble(tuned_models)
    stacking.fit(X_train, y_train)
    ensembles['stacking'] = stacking
    print("    Stacking Ensemble Trained!")

    return ensembles
