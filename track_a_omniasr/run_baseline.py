#!/usr/bin/env python3
"""Track A baselines: Omnilingual ASR on the Latin-script tier.

A1: omniASR_LLM_7B_v2, plain zero-shot (no language conditioning — twm is
    unsupported so a language code would be misleading).
A2: omniASR_LLM_7B_ZS, zero-shot in-context learning, conditioned on up to
    10 (audio, text) examples drawn from the train split.

Usage (inside omniasr_fairseq2 env, on a GPU node):
  python run_baseline.py --split dev
  python run_baseline.py --split test
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "prep"))
from score import load_tsv, score, write_results  # noqa: E402

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIPS_DIR = os.path.join(DATA_DIR, "prep", "clips_wav16k")
SPLITS_DIR = os.path.join(DATA_DIR, "prep", "splits")
OUT_DIR = os.path.join(os.path.dirname(__file__), "baseline")
N_CONTEXT = 10


def clip_path(utt_id):
    return os.path.join(CLIPS_DIR, utt_id + ".wav")


def per_recording_score(rows, hyps):
    from collections import defaultdict

    by_rec = defaultdict(lambda: ([], []))
    for row, hyp in zip(rows, hyps):
        refs, hs = by_rec[row["source_file"]]
        refs.append(row["lat_text"])
        hs.append(hyp)
    return {rec: score(refs, hs) for rec, (refs, hs) in by_rec.items()}


def run_a1(rows):
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    print("Loading omniASR_LLM_7B_v2 ...")
    pipeline = ASRInferencePipeline(model_card="omniASR_LLM_7B_v2")
    paths = [clip_path(r["utt_id"]) for r in rows]
    hyps = pipeline.transcribe(paths, batch_size=8)
    return hyps


def run_a2(rows, train_rows):
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline, ContextExample

    print("Loading omniASR_LLM_7B_ZS ...")
    pipeline = ASRInferencePipeline(model_card="omniASR_LLM_7B_ZS")
    context = [
        ContextExample(clip_path(r["utt_id"]), r["lat_text"]) for r in train_rows[:N_CONTEXT]
    ]
    paths = [clip_path(r["utt_id"]) for r in rows]
    hyps = pipeline.transcribe_with_context(
        paths, context_examples=[context] * len(paths), batch_size=4
    )
    return hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--only", default=None, choices=[None, "a1", "a2"])
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_tsv(os.path.join(SPLITS_DIR, f"{args.split}.tsv"))
    train_rows = load_tsv(os.path.join(SPLITS_DIR, "train.tsv"))
    refs = [r["lat_text"] for r in rows]

    if args.only in (None, "a1"):
        hyps = run_a1(rows)
        overall = score(refs, hyps)
        per_rec = per_recording_score(rows, hyps)
        write_results(
            os.path.join(OUT_DIR, f"a1_llm7b_v2_zeroshot_{args.split}.md"),
            per_rec,
            overall,
            extra_header=f"# A1: omniASR_LLM_7B_v2 zero-shot, {args.split} split",
        )
        with open(os.path.join(OUT_DIR, f"a1_llm7b_v2_zeroshot_{args.split}_hyps.tsv"), "w", encoding="utf-8") as f:
            for r, h in zip(rows, hyps):
                f.write(f"{r['utt_id']}\t{r['lat_text']}\t{h}\n")

    if args.only in (None, "a2"):
        hyps = run_a2(rows, train_rows)
        overall = score(refs, hyps)
        per_rec = per_recording_score(rows, hyps)
        write_results(
            os.path.join(OUT_DIR, f"a2_llm7b_zs_incontext_{args.split}.md"),
            per_rec,
            overall,
            extra_header=f"# A2: omniASR_LLM_7B_ZS zero-shot in-context ({N_CONTEXT} examples), {args.split} split",
        )
        with open(os.path.join(OUT_DIR, f"a2_llm7b_zs_incontext_{args.split}_hyps.tsv"), "w", encoding="utf-8") as f:
            for r, h in zip(rows, hyps):
                f.write(f"{r['utt_id']}\t{r['lat_text']}\t{h}\n")


if __name__ == "__main__":
    main()
