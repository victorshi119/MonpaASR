#!/usr/bin/env python3
"""Build per-fold fairseq2 manifests + asset cards for Track A LORO CV.

For each prep/splits/loro_<recording>_{train,dev}.tsv pair (see
prep/make_loro_folds.py), writes:
  track_a_omniasr/manifests_loro/<recording>/{train,dev}.{tsv,wrd}
  ~/.config/fairseq2/assets/monpa_loro_<recording>.yaml
    (dataset_family: manifest_asr_dataset, data: manifests_loro/<recording>,
    same tokenizer_ref as monpa_only_manifest.yaml -- lets a per-fold
    finetune/eval config reference dataset.name: monpa_loro_<recording>,
    same mechanism as the frozen split's monpa_only_manifest.yaml.)
"""
import csv
import glob
import os
import re

import soundfile as sf

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIPS_DIR = os.path.join(DATA_DIR, "prep", "clips_wav16k")
SPLITS_DIR = os.path.join(DATA_DIR, "prep", "splits")
MANIFESTS_LORO_DIR = os.path.join(os.path.dirname(__file__), "manifests_loro")
ASSETS_DIR = os.path.expanduser("~/.config/fairseq2/assets")


def write_manifest(rows, out_dir, split):
    os.makedirs(out_dir, exist_ok=True)
    tsv_path = os.path.join(out_dir, f"{split}.tsv")
    wrd_path = os.path.join(out_dir, f"{split}.wrd")
    with open(tsv_path, "w", encoding="utf-8") as tsv_f, open(wrd_path, "w", encoding="utf-8") as wrd_f:
        tsv_f.write(CLIPS_DIR + "\n")
        for r in rows:
            clip = os.path.join(CLIPS_DIR, r["utt_id"] + ".wav")
            n_samples = sf.info(clip).frames
            tsv_f.write(f"{r['utt_id']}.wav\t{n_samples}\n")
            wrd_f.write(r["lat_text"].strip() + "\n")
    return tsv_path, wrd_path


def main():
    os.makedirs(ASSETS_DIR, exist_ok=True)
    train_files = sorted(glob.glob(os.path.join(SPLITS_DIR, "loro_*_train.tsv")))
    for train_path in train_files:
        m = re.match(r"loro_(.+)_train\.tsv$", os.path.basename(train_path))
        held_out = m.group(1)
        dev_path = os.path.join(SPLITS_DIR, f"loro_{held_out}_dev.tsv")

        with open(train_path, encoding="utf-8") as f:
            train_rows = list(csv.DictReader(f, delimiter="\t"))
        with open(dev_path, encoding="utf-8") as f:
            dev_rows = list(csv.DictReader(f, delimiter="\t"))

        fold_dir = os.path.join(MANIFESTS_LORO_DIR, held_out)
        write_manifest(train_rows, fold_dir, "train")
        write_manifest(dev_rows, fold_dir, "dev")

        asset_path = os.path.join(ASSETS_DIR, f"monpa_loro_{held_out}.yaml")
        with open(asset_path, "w", encoding="utf-8") as f:
            f.write(
                f"name: monpa_loro_{held_out}\n"
                "dataset_family: manifest_asr_dataset\n"
                "dataset_config:\n"
                f"  data: {fold_dir}\n"
                "tokenizer_ref: omniASR_tokenizer_v1\n"
            )
        print(f"held out {held_out}: {len(train_rows)} train / {len(dev_rows)} dev -> {fold_dir}, {asset_path}")


if __name__ == "__main__":
    main()
