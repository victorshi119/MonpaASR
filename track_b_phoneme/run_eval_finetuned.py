#!/usr/bin/env python3
"""Score a fine-tuned Track B checkpoint (see run_finetune.py) on dev/test."""
import argparse
import csv
import json
import os
import sys

import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prep"))
from phone_tokenize import flatten_phones, is_unclear  # noqa: E402
from score import score, write_results  # noqa: E402

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIPS_DIR = os.path.join(DATA_DIR, "prep", "clips_wav16k")
SPLITS_DIR = os.path.join(DATA_DIR, "prep", "splits")
OUT_DIR = os.path.join(os.path.dirname(__file__), "baseline")


def per_recording_score(rows, hyps, refs):
    from collections import defaultdict

    by_rec = defaultdict(lambda: ([], []))
    for row, ref, hyp in zip(rows, refs, hyps):
        rs, hs = by_rec[row["source_file"]]
        rs.append(ref)
        hs.append(hyp)
    return {rec: score(rs, hs) for rec, (rs, hs) in by_rec.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out_dir", default=OUT_DIR)
    args = ap.parse_args()

    with open(os.path.join(args.checkpoint_dir, "phone_map.json"), encoding="utf-8") as f:
        surrogate_to_phone = json.load(f)

    with open(os.path.join(SPLITS_DIR, f"{args.split}.tsv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if not is_unclear(r["ipa_text"])]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = Wav2Vec2Processor.from_pretrained(args.checkpoint_dir)
    model = Wav2Vec2ForCTC.from_pretrained(args.checkpoint_dir).to(device).eval()

    def decode_surrogates(surrogate_text):
        return " ".join(surrogate_to_phone.get(ch, "?") for ch in surrogate_text if ch not in ("|", " "))

    hyps, refs = [], []
    for r in rows:
        audio, sr = sf.read(os.path.join(CLIPS_DIR, r["utt_id"] + ".wav"))
        inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = model(inputs.input_values.to(device)).logits
        pred_ids = torch.argmax(logits, dim=-1)
        surrogate_hyp = processor.batch_decode(pred_ids)[0]
        hyps.append(decode_surrogates(surrogate_hyp))
        # Same phone tokenizer + flat (word-boundary-dropped) join as decode_surrogates(),
        # so jiwer.wer below is a genuine phone-level PER, not a word-vs-phone granularity mismatch.
        refs.append(flatten_phones(r["ipa_text"]))

    overall = score(refs, hyps)
    per_rec = per_recording_score(rows, hyps, refs)
    model_tag = os.path.basename(args.checkpoint_dir.rstrip("/"))
    os.makedirs(args.out_dir, exist_ok=True)
    write_results(
        os.path.join(args.out_dir, f"b2_finetuned_{model_tag}_{args.split}.md"),
        per_rec,
        overall,
        extra_header=f"# B2: fine-tuned {model_tag}, {args.split} split (WER col=PER, phone-level)",
    )
    with open(os.path.join(args.out_dir, f"b2_finetuned_{model_tag}_{args.split}_hyps.tsv"), "w", encoding="utf-8") as f:
        for r, ref, h in zip(rows, refs, hyps):
            f.write(f"{r['utt_id']}\t{ref}\t{h}\n")


if __name__ == "__main__":
    main()
