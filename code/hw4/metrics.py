import pandas as pd


def accuracy(df):
    return (df["pred"] == df["answer"]).mean()


def accuracy_by_skill(df):
    correct = df["pred"] == df["answer"]
    table = correct.groupby(df["skill"]).agg(["mean", "size"])
    table.columns = ["accuracy", "n"]
    return table.sort_values("accuracy")


def compare(results):
    return pd.DataFrame({name: accuracy_by_skill(df)["accuracy"] for name, df in results.items()})
