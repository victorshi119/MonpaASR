#!/usr/bin/env python3
"""Build fairseq2 ManifestStorage-format train/dev manifests for the CTC fine-tune.

For split "train"/"dev" produces:
  manifests/<split>.tsv   first line = audio root dir, then "<relpath>\t<num_samples>"
  manifests/<split>.wrd   one Latin-text transcript per line, same order as .tsv
"""
import csv
import os

import soundfile as sf

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIPS_DIR = os.path.join(DATA_DIR, "prep", "clips_wav16k")
SPLITS_DIR = os.path.join(DATA_DIR, "prep", "splits")
OUT_DIR = os.path.join(os.path.dirname(__file__), "manifests")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for split, fs2_split in [("train", "train"), ("dev", "dev"), ("test", "test")]:
        with open(os.path.join(SPLITS_DIR, f"{split}.tsv"), encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))

        tsv_path = os.path.join(OUT_DIR, f"{fs2_split}.tsv")
        wrd_path = os.path.join(OUT_DIR, f"{fs2_split}.wrd")
        with open(tsv_path, "w", encoding="utf-8") as tsv_f, open(
            wrd_path, "w", encoding="utf-8"
        ) as wrd_f:
            tsv_f.write(CLIPS_DIR + "\n")
            for r in rows:
                clip = os.path.join(CLIPS_DIR, r["utt_id"] + ".wav")
                n_samples = sf.info(clip).frames
                tsv_f.write(f"{r['utt_id']}.wav\t{n_samples}\n")
                wrd_f.write(r["lat_text"].strip() + "\n")
        print(f"{fs2_split}: {len(rows)} utterances -> {tsv_path}, {wrd_path}")


if __name__ == "__main__":
    main()
