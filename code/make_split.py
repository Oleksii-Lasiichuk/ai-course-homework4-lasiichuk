from sklearn.model_selection import train_test_split

from hw4.data import SPLIT_FILE, load_data

VAL_SIZE = 300
SEED = 42


def main():
    train, _, _ = load_data()
    _, val = train_test_split(train, test_size=VAL_SIZE, stratify=train["skill"], random_state=SEED)
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    SPLIT_FILE.write_text("\n".join(sorted(val["id"])) + "\n")
    print(f"{len(val)} validation ids saved to {SPLIT_FILE}")
    print(val["skill"].value_counts().to_string())


if __name__ == "__main__":
    main()
