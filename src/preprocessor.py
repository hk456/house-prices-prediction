# src/preprocess.py
# Preprocess dataset

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def create_preprocessor(numeric_cols, categorical_cols):
    """
    Create a preprocessor that:
    1. Scales numeric features (StandardScaler)
    2. Encodes categorical features (OneHotEncoder)

    :param numeric_cols:
    :param categorical_cols:
    :return: preprocessor
    """

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])

    return preprocessor