"""Shared WER/CER/PER scoring helper used by all baseline/eval scripts."""
import csv

import jiwer


def load_tsv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def score(refs, hyps):
    """refs/hyps: lists of whitespace-tokenized strings (words or phones)."""
    wer = jiwer.wer(refs, hyps)
    cer = jiwer.cer(refs, hyps)
    return {"wer": wer, "cer": cer, "n": len(refs)}


def write_results(path, per_recording, overall, extra_header=None):
    with open(path, "w", encoding="utf-8") as f:
        if extra_header:
            f.write(extra_header + "\n\n")
        f.write("| Recording | N | WER/PER | CER |\n|---|---:|---:|---:|\n")
        for rec, m in per_recording.items():
            f.write(f"| {rec} | {m['n']} | {m['wer']*100:.1f}% | {m['cer']*100:.1f}% |\n")
        f.write(f"| **ALL** | {overall['n']} | {overall['wer']*100:.1f}% | {overall['cer']*100:.1f}% |\n")
    print(f"Wrote {path}")
