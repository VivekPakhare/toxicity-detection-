
import pandas as pd

# 1. Hate speech dataset
df = pd.read_csv("Hate_speech_dataset.csv")

print("\n===== HATE SPEECH LABELS =====")
print(df["label"].value_counts(dropna=False).sort_index())

valid = df.dropna(subset=["comment", "label"])

conflicts = valid.groupby("comment")["label"].nunique()
conflicting_comments = conflicts[conflicts > 1]

print("\nConflicting comments:", len(conflicting_comments))

if len(conflicting_comments) > 0:
    print(
        valid[valid["comment"].isin(conflicting_comments.index)]
        .sort_values("comment")
        .to_string(index=False)
    )

print("\n===== #NAME? RECORDS =====")
print("Count:", (df["comment"] == "#NAME?").sum())

# 2. Profanity list - encoding fix
profanity = pd.read_csv(
    "Hinglish_Profanity_List.csv",
    header=None,
    encoding="latin-1",
    engine="python",
    dtype=str
)

print("\n===== PROFANITY LIST RAW STRUCTURE =====")
print("Shape:", profanity.shape)
print(profanity.head(10).to_string(index=False, header=False))

# 3. THAR dataset
thar = pd.read_csv("THAR-Dataset.csv")

print("\n===== THAR SUBTASK RELATIONSHIP =====")
print(pd.crosstab(
    thar["SubTask1"],
    thar["SubTask2"],
    dropna=False
))
