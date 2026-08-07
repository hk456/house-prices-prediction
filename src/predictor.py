# src/predictor.py
# Make predictions on the test set
import numpy as np
import pandas as pd

def predict_test_set(model, X_test):
    """Make predictions on test set."""
    return model.predict(X_test)

def create_submission(predictions, test_ids, filename="submission.csv"):
    """Create submission file for Kaggle."""
    submission = pd.DataFrame({
        "Id": test_ids,
        "SalePrice": np.exp(predictions)
    })

    submission.to_csv(filename, index=False)
    print(f"Submission saved to {filename}")
    return submission

def predict_and_submit(model, X_test, test_ids, filename="submission.csv"):
    """Predict on test set and create submission file for Kaggle."""
    predictions = predict_test_set(model, X_test)
    return create_submission(predictions, test_ids, filename)