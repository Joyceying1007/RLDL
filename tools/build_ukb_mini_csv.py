#!/usr/bin/env python3
"""Build a participant-isolated mini CSV for UKB retinal age experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ["id", "filename", "label", "data_source", "split"]
SPLIT_TARGETS = {
    "train": "train_images",
    "validation": "val_images",
    "test": "test_images",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample a UKB retinal age mini CSV by participant within each split."
    )
    parser.add_argument("--input-csv", default="/mnt/usb/data/ukb_retinal_age_split.csv")
    parser.add_argument("--output-csv", default="/mnt/usb/data/ukb_retinal_age_mini.csv")
    parser.add_argument("--train-images", type=int, default=5000)
    parser.add_argument("--val-images", type=int, default=1000)
    parser.add_argument("--test-images", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def check_required_columns(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")


def sample_split(df: pd.DataFrame, split: str, target_images: int, seed: int) -> pd.DataFrame:
    split_df = df[df["split"] == split].copy()
    if split_df.empty:
        raise ValueError(f"No rows found for split: {split}")

    group_sizes = split_df.groupby("id", sort=False).size()
    shuffled_ids = group_sizes.sample(frac=1.0, random_state=seed).index.tolist()

    selected_ids = []
    selected_images = 0
    for participant_id in shuffled_ids:
        selected_ids.append(participant_id)
        selected_images += int(group_sizes.loc[participant_id])
        if selected_images >= target_images:
            break

    sampled = split_df[split_df["id"].isin(selected_ids)].copy()
    return sampled.sort_index()


def participant_overlap(df: pd.DataFrame) -> dict[str, int]:
    ids_by_split = {split: set(g["id"]) for split, g in df.groupby("split")}
    return {
        "train_validation": len(ids_by_split.get("train", set()) & ids_by_split.get("validation", set())),
        "train_test": len(ids_by_split.get("train", set()) & ids_by_split.get("test", set())),
        "validation_test": len(ids_by_split.get("validation", set()) & ids_by_split.get("test", set())),
    }


def print_stats(title: str, df: pd.DataFrame) -> None:
    print(title)
    for split in ["train", "validation", "test"]:
        split_df = df[df["split"] == split]
        print(f"  {split}: images={len(split_df)} participants={split_df['id'].nunique()}")


def main() -> None:
    args = parse_args()
    input_csv = Path(args.input_csv)
    output_csv = Path(args.output_csv)

    df = pd.read_csv(input_csv)
    check_required_columns(df)

    print("Input CSV:", input_csv)
    print("Columns:", list(df.columns))
    print_stats("Input split stats:", df)

    sampled_parts = []
    for split, arg_name in SPLIT_TARGETS.items():
        target = getattr(args, arg_name)
        sampled_parts.append(sample_split(df, split, target, args.seed))

    mini_df = pd.concat(sampled_parts, axis=0).sort_index()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    mini_df.to_csv(output_csv, index=False)

    print("Output CSV:", output_csv)
    print_stats("Output split stats:", mini_df)
    print("Participant overlap:", participant_overlap(mini_df))


if __name__ == "__main__":
    main()
