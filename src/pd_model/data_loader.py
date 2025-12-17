"""Data loading and preprocessing module."""

from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split


def load_credit_data(filepath: str) -> pd.DataFrame:
    """
    Load UCI Credit Card dataset from CSV file.

    Args:
        filepath: Path to the UCI_Credit_Card.csv file.

    Returns:
        pd.DataFrame: Loaded dataset.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the dataset has missing values.
    """
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)

    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # Check for missing values
    if df.isnull().sum().sum() > 0:
        raise ValueError("Dataset contains missing values")

    print("Data loaded successfully")
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the dataset by removing non-predictive columns.

    Args:
        df: Input dataframe.

    Returns:
        pd.DataFrame: Preprocessed dataframe.
    """
    print("Preprocessing data...")

    # Drop ID column if it exists
    if 'ID' in df.columns:
        df = df.drop(columns=['ID'])
        print("Dropped ID column")

    print(f"Preprocessed dataset shape: {df.shape}")
    return df


def get_feature_target(
    df: pd.DataFrame,
    target_col: str = 'default payment next month'
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate features and target variable.

    Args:
        df: Input dataframe.
        target_col: Name of the target column.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: Features (X) and target (y).

    Raises:
        ValueError: If target column is not in dataframe.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    print(f"Features shape: {X.shape}")
    print(f"Target distribution: {y.value_counts().to_dict()}")

    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and testing sets with stratification.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Proportion of dataset to include in test split.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple: X_train, X_test, y_train, y_test.
    """
    print(f"Splitting data with test_size={test_size}, random_state={random_state}...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    return X_train, X_test, y_train, y_test
