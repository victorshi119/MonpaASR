#!/usr/bin/env python3
"""Track B1 baseline: facebook/wav2vec2-xlsr-53-espeak-cv-ft zero-shot phoneme ASR.

Scores against the IPA tier (ipa_text) using PER (phone error rate, via CER
over whitespace-joined phones) since the model's own phone segmentation
won't align 1:1 with Monpa's tie-bar affricates.

Usage (needs torch+transformers+soundfile+jiwer, e.g. corsal_boro env):
  python run_baseline.py --split dev
  python run_baseline.py --split test
"""
import argparse
import os
import sys

import soundfile as sf
import torch
from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2PhonemeCTCTokenizer,
    Wav2Vec2Processor,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "prep"))
from score import load_tsv, score, write_results  # noqa: E402

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIPS_DIR = os.path.join(DATA_DIR, "prep", "clips_wav16k")
SPLITS_DIR = os.path.join(DATA_DIR, "prep", "splits")
OUT_DIR = os.path.join(os.path.dirname(__file__), "baseline")
MODEL_ID = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"


def per_recording_score(rows, hyps, ref_key="ipa_text"):
    from collections import defaultdict

    by_rec = defaultdict(lambda: ([], []))
    for row, hyp in zip(rows, hyps):
        refs, hs = by_rec[row["source_file"]]
        refs.append(row[ref_key])
        hs.append(hyp)
    return {rec: score(refs, hs) for rec, (refs, hs) in by_rec.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_tsv(os.path.join(SPLITS_DIR, f"{args.split}.tsv"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_ID} on {device} ...")
    # Wav2Vec2PhonemeCTCTokenizer.from_pretrained() tries to init an espeak-ng
    # backend (for phonemizing raw text) and, on this cluster, has no espeak-ng
    # binary available -- it fails silently and returns False instead of the
    # tokenizer. We only need it to decode predicted phone ids back to phone
    # strings, not to phonemize text, so build it directly with
    # do_phonemize=False to skip the espeak backend entirely.
    from huggingface_hub import hf_hub_download

    vocab_path = hf_hub_download(MODEL_ID, "vocab.json")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
    tokenizer = Wav2Vec2PhonemeCTCTokenizer(vocab_path, do_phonemize=False)
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).to(device).eval()

    hyps = []
    for r in rows:
        audio, sr = sf.read(os.path.join(CLIPS_DIR, r["utt_id"] + ".wav"))
        inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = model(inputs.input_values.to(device)).logits
        pred_ids = torch.argmax(logits, dim=-1)
        hyp = processor.batch_decode(pred_ids)[0]
        hyps.append(hyp)

    refs = [r["ipa_text"] for r in rows]
    overall = score(refs, hyps)
    per_rec = per_recording_score(rows, hyps)
    write_results(
        os.path.join(OUT_DIR, f"b1_espeak_cv_ft_zeroshot_{args.split}.md"),
        per_rec,
        overall,
        extra_header=f"# B1: {MODEL_ID} zero-shot, {args.split} split (WER col=PER, phone-level)",
    )
    with open(os.path.join(OUT_DIR, f"b1_espeak_cv_ft_zeroshot_{args.split}_hyps.tsv"), "w", encoding="utf-8") as f:
        for r, h in zip(rows, hyps):
            f.write(f"{r['utt_id']}\t{r['ipa_text']}\t{h}\n")


if __name__ == "__main__":
    main()
