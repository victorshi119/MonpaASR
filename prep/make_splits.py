#!/usr/bin/env python3
"""Freeze a session-level train/dev/test split over prep/segments.tsv.

Random utterance-level splitting would leak session/speaker/topic context
between train and eval (see ASR_PLAN.md section 4.3) — instead we hold out
whole recordings:

  test: 20241121_022_01   dev: 20241113_022_01   train: everything else
"""
import csv
import os

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEGMENTS_TSV = os.path.join(DATA_DIR, "prep", "segments.tsv")
SPLITS_DIR = os.path.join(DATA_DIR, "prep", "splits")

TEST_RECORDINGS = {"20241121_022_01"}
DEV_RECORDINGS = {"20241113_022_01"}


def split_name(source_file):
    if source_file in TEST_RECORDINGS:
        return "test"
    if source_file in DEV_RECORDINGS:
        return "dev"
    return "train"


def main():
    os.makedirs(SPLITS_DIR, exist_ok=True)
    with open(SEGMENTS_TSV, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)

    buckets = {"train": [], "dev": [], "test": []}
    for row in rows:
        buckets[split_name(row["source_file"])].append(row)

    fieldnames = rows[0].keys()
    for name, bucket_rows in buckets.items():
        out_path = os.path.join(SPLITS_DIR, f"{name}.tsv")
        with open(out_path, "w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            writer.writerows(bucket_rows)
        dur = sum(float(r["duration_s"]) for r in bucket_rows)
        print(f"{name}: {len(bucket_rows)} utterances, {dur/60:.2f} min -> {out_path}")


if __name__ == "__main__":
    main()
