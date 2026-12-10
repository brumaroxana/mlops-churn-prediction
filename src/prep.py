"""Step 1 of the Azure ML pipeline: clean the raw data and split train/test."""
import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from features import FEATURES, TARGET, clean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Raw CSV file")
    parser.add_argument("--output", required=True, help="Folder for train.csv / test.csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw = pd.read_csv(args.data)
    print(f"Raw data: {raw.shape[0]} rows, {raw.shape[1]} columns")

    df = clean(raw)[FEATURES + [TARGET]]
    print(f"Clean data: {df.shape[0]} rows, churn rate {df[TARGET].mean():.3f}")

    train, test = train_test_split(
        df, test_size=args.test_size, random_state=args.seed, stratify=df[TARGET]
    )
    os.makedirs(args.output, exist_ok=True)
    train.to_csv(os.path.join(args.output, "train.csv"), index=False)
    test.to_csv(os.path.join(args.output, "test.csv"), index=False)
    print(f"Wrote {len(train)} train rows and {len(test)} test rows to {args.output}")


if __name__ == "__main__":
    main()
