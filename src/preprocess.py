import pandas as pd


def preprocess_data(df):
    processed_df = df.copy()

    processed_df["overtime"] = processed_df["overtime"].map({"Yes": 1, "No": 0})

    processed_df = pd.get_dummies(
        processed_df,
        columns=["department"],
        drop_first=True
    )

    return processed_df