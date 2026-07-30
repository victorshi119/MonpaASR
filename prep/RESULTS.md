# Monpa (twm) ASR — consolidated results

Per §7 of `ASR_PLAN.md`. All splits are single held-out recordings (dev = `20241113_022_01`, N=49; test = `20241121_022_01`, N=55).

## Track A — Latin script (WER / CER, unless noted)

| System | dev WER | dev CER | test WER | test CER |
|---|---:|---:|---:|---:|
| A1: `omniASR_LLM_7B_v2` zero-shot | 111.7% | 80.5% | 117.9% | 84.7% |
| A2: `omniASR_LLM_7B_ZS` zero-shot in-context (10 ex) | 82.3% | 31.1% | 85.9% | 34.0% |
| A3: `omniASR_CTC_300M_v2` fine-tuned (3000 steps) | 45.4% | 12.9%¹ | 58.7% | 17.1%¹ |

¹ A3's second column is UER (native `omniASR_tokenizer_v1` subword-unit error rate) from the eval recipe's own reporting, not char-level CER like A1/A2 — not directly comparable, but included as the finer-grained number the recipe produces.

## Track B — IPA phoneme (PER / CER)

| System | dev PER | dev CER | test PER | test CER |
|---|---:|---:|---:|---:|
| B1: `wav2vec2-xlsr-53-espeak-cv-ft` zero-shot | 317.1%² | 78.3% | 355.6%² | 82.6% |
| B2: fine-tuned `wav2vec2-xlsr-53-espeak-cv-ft` | 21.1% | 15.8% | 25.4% | 18.5% |

² B1's "PER" isn't a true phone-level PER — the base model's own espeak phone inventory doesn't align 1:1 with Monpa's tie-bar-segmented phones, so jiwer.wer over that mismatched granularity mostly measures length/tokenization mismatch, not real phone accuracy (see `run_baseline.py` docstring); CER is the more meaningful number for B1. B2's PER is a genuine phone-level metric (both ref and hyp tokenized through the same tie-bar-safe `phone_tokenize.flatten_phones`, since B2 uses Monpa's own trained phone vocab) — B1 and B2 PER columns are not apples-to-apples.

## Takeaways so far

- **A3 (small CTC fine-tune) beats both Track A zero-shot baselines by a wide margin** — confirms the plan's hypothesis (§5, A3) that fine-tuning the smaller CTC checkpoint is competitive with, and here clearly better than, the 7B LLM baselines on this low-resource language, despite only ~18 min of training audio (train split, 306 utterances).
- A2 (in-context) is still a large improvement over A1 (plain zero-shot), confirming Monpa is effectively unseen by the model family and in-context conditioning helps substantially — but fine-tuning helps more.
- dev vs test gap (45.4% → 58.7% WER) is consistent with only one recording per eval split — treat as a per-recording/session effect, not necessarily generalization headroom, given the leave-few-out regime noted in §4.3/§8.
- **B2 (phoneme CTC fine-tune) is the best-scoring system in either track** (21.1%/25.4% true phone-level PER) — fine-tuning on Monpa's own phone vocab fixes the inventory mismatch that made B1's zero-shot phoneme baseline nearly unusable (317.1%/355.6%, though that number itself is inflated by a tokenization-granularity mismatch, not just poor predictions — see note ²). Confirms the same pattern as Track A: a small fine-tune on ~18 min of data beats zero-shot by a wide margin once the target inventory doesn't match the pretrained model's.
- Both tracks now point the same direction: for this low-resource, unseen-language setting, a cheap fine-tune of a small CTC model clearly outperforms zero-shot use of larger pretrained models (LLM-based or phoneme-based), and is the right near-term system if any deployment is needed — see the open recommendation write-up item in the checklist.
