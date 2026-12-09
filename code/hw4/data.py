from pathlib import Path

import pandas as pd

SPLIT_FILE = Path(__file__).resolve().parent.parent / "splits" / "val_ids.txt"
DATA_DIR_CANDIDATES = [
    Path("/kaggle/input"),
    Path(__file__).resolve().parents[3] / "data",
    Path("data"),
]


def find_data_dir():
    for root in DATA_DIR_CANDIDATES:
        if root.exists():
            found = sorted(root.rglob("train.csv"))
            if found:
                return found[0].parent
    raise FileNotFoundError("train.csv not found")


def load_data(data_dir=None):
    data_dir = Path(data_dir) if data_dir else find_data_dir()
    train = pd.read_csv(data_dir / "train.csv", dtype={"answer": str})
    test = pd.read_csv(data_dir / "test.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    return train, test, sample


def split_train(train):
    val_ids = set(SPLIT_FILE.read_text().split())
    is_val = train["id"].isin(val_ids)
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)


def find_previous(name):
    found = sorted(Path("/kaggle/input").rglob(name))
    return pd.read_csv(found[0], dtype=str) if found else None
