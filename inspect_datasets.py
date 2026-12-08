
import pandas as pd

files = [
    "THAR-Dataset.csv",
    "Hate_speech_dataset.csv",
    "Hinglish_Profanity_List.csv"
]

for file in files:
    print("\n" + "=" * 60)
    print("DATASET:", file)
    print("=" * 60)

    try:
        df = pd.read_csv(file)
    except UnicodeDecodeError:
        df = pd.read_csv(file, encoding="latin-1")

    print("\nShape:", df.shape)
    print("\nColumns:", df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    for column in df.columns:
        if column.lower() in ["label", "subtask1", "subtask2"]:
            print(f"\nValue counts for {column}:")
            print(df[column].value_counts(dropna=False))
