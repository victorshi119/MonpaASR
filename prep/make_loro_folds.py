#!/usr/bin/env python3
"""Generate leave-one-recording-out (LORO) CV folds over prep/segments.tsv.

Per ASR_PLAN.md section 4.3 / prep/RESULTS.md's open item: the frozen
train/dev/test split (make_splits.py) uses only 2 of 6 recordings for eval,
so a single held-out WER/PER number is really a per-recording result, not a
population estimate. This produces all 6 leave-one-recording-out folds
(train = other 5 recordings, dev = the held-out one) so both tracks' fine-
tunes can be re-run per fold and the eval numbers aggregated.

Writes prep/splits/loro_<recording>_{train,dev}.tsv (same schema as the
existing splits/*.tsv), one pair per recording.
"""
import csv
import os

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEGMENTS_TSV = os.path.join(DATA_DIR, "prep", "segments.tsv")
SPLITS_DIR = os.path.join(DATA_DIR, "prep", "splits")


def main():
    os.makedirs(SPLITS_DIR, exist_ok=True)
    with open(SEGMENTS_TSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    recordings = sorted({r["source_file"] for r in rows})
    fieldnames = list(rows[0].keys())

    print(f"{len(recordings)} recordings, {len(rows)} utterances total")
    for held_out in recordings:
        train_rows = [r for r in rows if r["source_file"] != held_out]
        dev_rows = [r for r in rows if r["source_file"] == held_out]

        for name, bucket_rows in [("train", train_rows), ("dev", dev_rows)]:
            out_path = os.path.join(SPLITS_DIR, f"loro_{held_out}_{name}.tsv")
            with open(out_path, "w", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(out, fieldnames=fieldnames, delimiter="\t")
                writer.writeheader()
                writer.writerows(bucket_rows)
        dur = sum(float(r["duration_s"]) for r in dev_rows)
        print(f"held out {held_out}: train={len(train_rows)}, dev={len(dev_rows)} ({dur/60:.2f} min)")


if __name__ == "__main__":
    main()
