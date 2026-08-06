# src/feature_engineering.py
import numpy as np


def log_transform_target(y):
    """Apply log transformation to the target variable."""
    return np.log(y)


def create_interaction_features(df):
    """Create interaction terms between key features."""
    # Total square footage = Living area + Basement
    if 'GrLivArea' in df.columns and 'TotalBsmtSF' in df.columns:
        df['TotalSF'] = df['GrLivArea'] + df['TotalBsmtSF']

    # Quality * Area
    if 'OverallQual' in df.columns and 'GrLivArea' in df.columns:
        df['QualityArea'] = df['OverallQual'] * df['GrLivArea']

    # Age = Current year - YearBuilt
    if 'YearBuilt' in df.columns:
        df['Age'] = 2025 - df['YearBuilt']

    # Drop redundant columns (only if they exist)
    cols_to_drop = ['GrLivArea', 'TotalBsmtSF', 'OverallQual', 'OverallCond', 'YearBuilt']
    cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    df = df.drop(columns=cols_to_drop, errors='ignore')

    return df