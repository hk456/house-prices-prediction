# src/data_cleaning.py
# Check missing values, plot them, clean them

from sklearn.impute import SimpleImputer


def drop_high_missing_cols(X, threshold=0.5):
    """
    Drop missing values more than 'threshold' fraction of missing values 
    
    :param X: DataFrame
    :param threshold: float (0.0 to 1.0) - columns with missing % > threshold will be dropped
    :return: DataFrame with high-missing columns removed
    """

    # Calculate missing ratio for each column
    missing_ratio = X.isnull().mean()

    # Select columns with missing ratio more than threshold
    cols_to_drop = missing_ratio[missing_ratio > threshold].index.tolist()

    # Remove those selected columns
    X_clean = X.drop(columns=cols_to_drop, errors='ignore')

    return X_clean

def handle_missing_values(X, strategy='median'):
    """
    Handles missing values in the numerical columns using SimpleImputer
    :param X:
    :param strategy:
    :return:
    """
    numeric_columns = X.select_dtypes(include=['float64', 'int64']).columns
    categorical_columns = X.select_dtypes(include=['object', 'category']).columns

    # Impute numerical columns
    if len(numeric_columns) > 0:
        num_imputer = SimpleImputer(strategy=strategy)
        X[numeric_columns] = num_imputer.fit_transform(X[numeric_columns])

    # Impute categorical columns with most frequent data
    if len(categorical_columns) > 0:
        cat_imputer = SimpleImputer(strategy='most_frequent')
        X[categorical_columns] = cat_imputer.fit_transform(X[categorical_columns])

    return X

def drop_columns_with_single_value(X):
    """
    Drop columns with single unique value (useless for prediction)
    :param X: DataFrame
    :return:
    """
    cols_to_drop = [col for col in X.columns if X[col].unique().shape[0] == 1]
    X_clean = X.drop(columns=cols_to_drop, errors='ignore')
    print(f"Dropped {len(cols_to_drop)} columns")
    return X_clean