from datasets import load_dataset
import pandas as pd
from pathlib import Path

DATA_DIR = Path("dataset")
DATA_DIR.mkdir(exist_ok=True)

print("Downloading dataset from Hugging Face...")

dataset = load_dataset("syedkhalid076/Sentiment-Analysis")

test_df = dataset["test"].to_pandas()

print("Saving test dataset locally...")

test_df.to_csv(DATA_DIR / "test.csv", index=False)

print("Dataset saved", len(test_df))