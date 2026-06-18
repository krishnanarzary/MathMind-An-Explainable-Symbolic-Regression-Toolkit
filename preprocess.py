import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split(path_or_df, test_size=0.2):
    """
    Accepts a CSV path or a pandas DataFrame.
    Ensures feature column names are x0, x1, ..., target is last column.
    Returns X_train, X_test, y_train, y_test as pandas DataFrames/Series.
    """
    if isinstance(path_or_df, pd.DataFrame):
        df = path_or_df.copy()
    else:
        df = pd.read_csv(path_or_df)

    df = df.dropna().reset_index(drop=True)

    # If only two columns assume x and y
    if df.shape[1] == 2:
        df.columns = ["x0", "target"]
    else:
        # If columns are not named x0.. rename feature columns
        n_features = df.shape[1] - 1
        feature_names = [f"x{i}" for i in range(n_features)]
        colnames = feature_names + ["target"]
        df.columns = colnames

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    return train_test_split(X, y, test_size=test_size, random_state=42)
