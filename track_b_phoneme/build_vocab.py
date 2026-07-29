#!/usr/bin/env python3
"""Build vocab.json (HF Wav2Vec2CTCTokenizer format) + phone_map.json from the
Monpa IPA training text, using the tie-bar-safe tokenizer in phone_tokenize.py.

Vocab is built from the TRAIN split only (dev/test must not leak new phones
into the vocabulary a model could never have learned).
"""
import csv
import json
import os

from phone_tokenize import PhoneVocab, is_unclear

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_DIR = os.path.join(DATA_DIR, "prep", "splits")
OUT_DIR = os.path.join(os.path.dirname(__file__), "vocab")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(SPLITS_DIR, "train.tsv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    texts = [r["ipa_text"] for r in rows]
    n_unclear = sum(1 for t in texts if is_unclear(t))
    usable_texts = [t for t in texts if not is_unclear(t)]

    pv = PhoneVocab.from_texts(usable_texts)
    vocab = pv.to_vocab_json()

    with open(os.path.join(OUT_DIR, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "phone_map.json"), "w", encoding="utf-8") as f:
        json.dump(pv.surrogate_to_phone, f, ensure_ascii=False, indent=2)

    n_phones = len(pv.surrogate_to_phone)
    print(f"train utterances: {len(rows)} ({n_unclear} skipped as unclear/'???')")
    print(f"distinct phones: {n_phones}")
    print(f"vocab size (incl. |, [UNK], [PAD]): {len(vocab)}")
    print("phones:", " ".join(sorted(pv.surrogate_to_phone.values())))


if __name__ == "__main__":
    main()
