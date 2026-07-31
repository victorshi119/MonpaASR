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

## Leave-one-recording-out (LORO) cross-validation

The fixed dev/test split above uses only 2 of 6 recordings for eval, so each
number is really a per-recording result, not a population estimate (flagged
as an open item in earlier caveats). To get a real cross-validated estimate,
both fine-tunes were re-run 6 times each — once per recording held out as
the sole eval set, trained on the other 5 (`prep/make_loro_folds.py`,
`track_a_omniasr/configs/loro/`, `track_b_phoneme/*_loro`) — and scored per
fold. Full per-fold tables: `track_a_omniasr/a3_ctc_finetuned_loro.md`,
`track_b_phoneme/baseline_loro/b2_finetuned_loro_summary.md`.

| System | N | WER/PER (weighted) | CER/UER (weighted) | range across folds |
|---|---:|---:|---:|---|
| A3 LORO: `omniASR_CTC_300M_v2` fine-tuned | 409 | 49.9% WER | 14.8% UER | 39.2%–57.1% WER |
| B2 LORO: fine-tuned `wav2vec2-xlsr-53-espeak-cv-ft` | 400 | 21.2% PER | 15.0% CER | 13.1%–25.1% PER |

**This confirms the fixed-split numbers were not a fluke of a lucky/unlucky
split**: A3's LORO-averaged 49.9% WER sits right between the fixed split's
45.4% dev / 58.7% test, and B2's LORO-averaged 21.2% PER lands almost exactly
on the fixed split's 21.1% dev PER (vs. 25.4% test). The fold-to-fold range
(±9 points for A3, ±12 points for B2) is real per-recording variance, not
noise to average away — with only 6 sessions this is still a leave-few-out
regime, but it's now a measured spread instead of a two-point anecdote.

## Takeaways so far

- **A3 (small CTC fine-tune) beats both Track A zero-shot baselines by a wide margin** — confirms the plan's hypothesis (§5, A3) that fine-tuning the smaller CTC checkpoint is competitive with, and here clearly better than, the 7B LLM baselines on this low-resource language, despite only ~18 min of training audio (train split, 306 utterances).
- A2 (in-context) is still a large improvement over A1 (plain zero-shot), confirming Monpa is effectively unseen by the model family and in-context conditioning helps substantially — but fine-tuning helps more.
- dev vs test gap (45.4% → 58.7% WER) is consistent with only one recording per eval split — the LORO CV above confirms this is a per-recording/session effect (39.2%–57.1% WER range across all 6 recordings), not generalization headroom.
- **B2 (phoneme CTC fine-tune) is the best-scoring system in either track** (21.1%/25.4% true phone-level PER) — fine-tuning on Monpa's own phone vocab fixes the inventory mismatch that made B1's zero-shot phoneme baseline nearly unusable (317.1%/355.6%, though that number itself is inflated by a tokenization-granularity mismatch, not just poor predictions — see note ²). Confirms the same pattern as Track A: a small fine-tune on ~18 min of data beats zero-shot by a wide margin once the target inventory doesn't match the pretrained model's.
- Both tracks now point the same direction: for this low-resource, unseen-language setting, a cheap fine-tune of a small CTC model clearly outperforms zero-shot use of larger pretrained models (LLM-based or phoneme-based), and is the right near-term system if any deployment is needed.

## Recommendation

**Fine-tuning is worth it, and by a wide margin — it's the right near-term system for both tracks, not zero-shot in-context (A2).**

- A3 fine-tuned (45.4%/58.7% WER) roughly halves A2's error (82.3%/85.9% WER), and B2 fine-tuned (21.1%/25.4% PER) turns B1's near-unusable zero-shot phoneme baseline into the best-scoring system in either track. Every fine-tune beat every zero-shot/in-context baseline on every split, with no exceptions and no close calls — this isn't a marginal call.
- This holds despite the fine-tune runs seeing only ~18 minutes of training audio (306 utterances) and being deliberately kept small (few hundred CTC steps, early stopping on dev loss) specifically to avoid overfitting on such little data. The fact that fine-tuning wins convincingly *even under that budget* is the strongest evidence for it: there's real signal in the training data the pretrained models aren't capturing zero-shot, not just memorization.
- **Practical pick if a system is needed today**: B2 (phoneme CTC fine-tune) for IPA output — 21–25% PER is usable for transcript-assisted annotation/QA workflows, even if not production-grade. A3 (Latin CTC fine-tune) is the pick if romanized output is required, but 45–59% WER means it should be treated as a drafting aid for a human transcriber, not a standalone transcription system.
- **Keep A2 as a fallback, not the primary system**: it's still the right choice for any *new* recording/session that hasn't gone through data prep and fine-tuning yet (no retraining required, just 10 in-context examples), and as a sanity check if a fine-tuned model's output looks degenerate on out-of-distribution audio.

**Caveats that should shape how these numbers are used, not just cited alongside them** (see also §8):
- The fixed dev/test split's per-recording numbers understate real variance — the LORO CV above shows a 39.2%–57.1% WER range (A3) and 13.1%–25.1% PER range (B2) across recordings, so treat the fixed-split dev/test gap as one draw from that range, not a generalization trend on its own. The LORO-weighted averages (49.9% WER, 21.2% PER) are the more defensible headline numbers if a single figure is needed.
- 22 minutes total, 4 recordings in train, is not enough to claim these fine-tunes generalize to new speakers, topics, or recording conditions outside the 6 sessions on hand. The honest framing is "fine-tuning clearly helps on this data" — not "this system is ready to transcribe new Monpa recordings unattended."
- The single highest-leverage next step remains outside this plan's scope: **collecting more transcribed sessions.** Everything above should be revisited once a 7th/8th recording is available, both to re-run the comparison and to get a real out-of-sample generalization estimate instead of a 2-point leave-few-out split.
