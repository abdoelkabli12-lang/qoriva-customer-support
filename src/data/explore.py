from src.data.load_dataset import load_customer_support_dataset
import pandas as pd


def inspect_structure(ds):
    print("Available splits:", list(ds.keys()))

    for split_name, split_data in ds.items():
        print(f"\nSplit: {split_name}")
        print("Shape:", split_data.shape)
        print("Columns:", split_data.column_names)


def check_missing_values(df):
    print("\nMissing values:")
    print(df.isna().sum())


def check_duplicates(df):
    full_duplicates = df.duplicated().sum()
    duplicate_instructions = df["instruction"].duplicated().sum()

    print("\nDuplicate analysis:")
    print("Fully duplicated rows:", full_duplicates)
    print("Repeated instructions:", duplicate_instructions)


def analyze_distribution(df, column):
    print(f"\nDistribution of {column}:")
    print(df[column].value_counts())


def inspect_samples(df, n=5, random_state=42):
    samples = df.sample(n=n, random_state=random_state)

    print("\nRandom samples:")

    for index, row in samples.iterrows():
        print(f"\nExample {index}")
        print("Instruction:", row["instruction"])
        print("Category:", row["category"])
        print("Intent:", row["intent"])
        print("Response:", row["response"])
        print("-" * 80)


def explore_dataset():
    ds = load_customer_support_dataset()

    inspect_structure(ds)

    df = pd.DataFrame(ds["train"])

    check_missing_values(df)
    check_duplicates(df)

    analyze_distribution(df, "category")
    analyze_distribution(df, "intent")

    inspect_samples(df)


if __name__ == "__main__":
    explore_dataset()
