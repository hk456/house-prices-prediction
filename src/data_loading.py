# src/data_loader.py
# Load kaggle dataset of house prediction
import pandas as pd

def load_data():
    """
    Loads the House Prices train and test datasets from CSV files.

    :return:
        X_train: DataFrame with features (drop SalePrice)
        X_test: DataFrame with features (no SalePrice column)
        y_train: Series with SalePrice target
    """

    # Load raw data
    train_df = pd.read_csv('../data/raw/train.csv')
    test_df = pd.read_csv('../data/raw/test.csv')

    # Separate target (SalePrice) from rest of the features
    y_train = train_df['SalePrice']
    X_train = train_df.drop('SalePrice', axis=1)

    # X_test already has no SalePrice column
    X_test = test_df

    return X_train, X_test, y_train

def load_train_data():
    """Load only the training data"""
    train_df = pd.read_csv('../data/raw/train.csv')
    return train_df

def load_test_data():
    """Load only the test data"""
    test_df = pd.read_csv('../data/raw/test.csv')
    return test_df