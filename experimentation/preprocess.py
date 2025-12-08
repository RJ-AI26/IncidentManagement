import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings('ignore')

DATA_PATH = '/Users/snehajathar/Documents/COM774/enhanced_data_with_headers.csv'
TARGET_COLUMN = 'Severity'


def preprocess_data(df, feature_set_type, output_file="processed_data.csv"):
    """
    Preprocess the entire dataset without splitting.
    Saves the full processed X and y into a CSV file.
    """

    # Remove ID column if present
    df = df.drop(columns=['Incident_ID'], errors='ignore')

    # Fill missing categorical values
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna('Missing')

    # Fill missing numeric values
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(0)

    # Target
    y = df[TARGET_COLUMN]

    # Select feature set
    if feature_set_type == 'original':
        new_cols = [
            'Severity', 'Component_Affected', 'Detection_Method',
            'Time_to_Detect_min', 'Time_to_Resolve_min', 'Root_Cause_Category',
            'Team_Assigned', 'Deployment_Related', 'Escalation_Count'
        ]
        X = df.drop(columns=new_cols, errors='ignore')
        X = X.drop(columns=[TARGET_COLUMN], errors='ignore')
    else:
        X = df.drop(columns=[TARGET_COLUMN], errors='ignore')

    # One-hot encode categorical features
    X = pd.get_dummies(X, drop_first=True)

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Combine X + y
    processed_df = X.copy()
    processed_df[TARGET_COLUMN] = y_encoded

    # Save output
    processed_df.to_csv(output_file, index=False)
    print(f"Saved processed dataset → {output_file}")

    return processed_df


def main():
    try:
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded dataset with {len(df)} rows.")
    except Exception as e:
        print("Error loading the dataset:", e)
        return

    # Preprocess using ORIGINAL feature set
    preprocess_data(
        df.copy(),
        feature_set_type="original",
        output_file="processed_original_features.csv"
    )

    # Preprocess using ALL features
    preprocess_data(
        df.copy(),
        feature_set_type="all",
        output_file="processed_all_features.csv"
    )

    print("\nPreprocessing complete.")


if __name__ == "__main__":
    main()
