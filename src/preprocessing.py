import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


def load_data(path):
    """
    Load dataset from CSV file.
    """
    return pd.read_csv(path)


def handle_missing_values(df):
    """
    Fill missing values using most frequent strategy.
    """
    imputer = SimpleImputer(strategy='most_frequent')

    df[df.columns] = imputer.fit_transform(df)

    return df


def encode_features(df):
    """
    Encode categorical columns into numerical values.
    """
    encoder = LabelEncoder()

    for col in df.select_dtypes(include='object').columns:
        df[col] = encoder.fit_transform(df[col])

    return df


def scale_features(X):
    """
    Scale feature values using StandardScaler.
    """
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled


def split_data(X, y):
    """
    Split dataset into training and testing sets.
    """
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


def preprocess_pipeline(path):
    """
    Complete preprocessing workflow.
    """

    # Load dataset
    df = load_data(path)

    # Handle missing values
    df = handle_missing_values(df)

    # Encode categorical values
    df = encode_features(df)

    # Split features and target
    X = df.drop("safety_score", axis=1)
    y = df["safety_score"]

    # Scale features
    X = scale_features(X)

    # Train-test split
    X_train, X_test, y_train, y_test = split_data(X, y)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    X_train, X_test, y_train, y_test = preprocess_pipeline(
        "data/raw/safety_data.csv"
    )

    print("Preprocessing completed successfully!")

    print("Training Data Shape:", X_train.shape)
    print("Testing Data Shape:", X_test.shape)