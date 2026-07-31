# Monpa (twm) ASR

A pilot project testing whether automatic speech recognition (ASR) is usable
for Monpa (ISO 639-3 `twm`), a low-resource language with a small amount of
transcribed field-recording data available so far.

---

## Summary for non-specialists

**Question:** Given only ~22 minutes of transcribed Monpa speech (6 recordings,
411 short utterances), can an off-the-shelf speech recognition model be
adapted to transcribe Monpa automatically — and is it good enough to be
useful?

**Short answer: not as a stand-alone system, but yes as a drafting aid, and
the phonetic (IPA) output is closer to usable than the romanized output.**

We tried two independent approaches ("tracks"), because the data comes
transcribed two ways — a phonetic transcription in IPA and a romanized
("Latin-letter") transcription:

- **Track A** — Meta's Omnilingual ASR, targeting the **romanized** text.
- **Track B** — Meta's Wav2Vec2 phoneme model, targeting the **IPA phonetic**
  text.

For each track we measured three things: (1) the pretrained model with no
changes at all ("zero-shot" — Monpa is a language it has never seen), (2) the
same pretrained model given a handful of Monpa examples at prediction time
with no retraining ("in-context", Track A only), and (3) the model after a
short, cheap fine-tuning run on our Monpa data.

| | Zero-shot | Fine-tuned | What the fine-tuned score means |
|---|---:|---:|---|
| Track A (romanized) | ~112–118% word-error | **~50% word-error** (cross-validated) | About half the words come out wrong — usable as a rough first-pass draft for a human to correct, not as a final transcript. |
| Track B (IPA phones) | not usable (see note below) | **~21% phone-error** (cross-validated) | About 4 in 5 phones come out right — usable to speed up manual phonetic transcription/QA, still needs human review. |

*(Error rates above 100% are possible — the model can insert extra wrong
words, not just get real ones wrong.)*

### Demo: model output vs. the gold (human) transcript

These are real examples from the held-out test recording (`20241121_022_01`)
— i.e. the model never saw these clips during training. Same 4 utterances
shown in both scripts so you can compare directly. **Bold** marks where the
model's output differs from the gold transcript.

**Track A — romanized text (fine-tuned `omniASR_CTC_300M_v2`)**

| Gold | Model prediction |
|---|---|
| da otso tamchiti zi nge betang phom naimo thek ni | da otso tamchiti zi nge betang **phum naimi thyek** ni |
| mak baksar naik | mak **baksa** naik |
| totpalar thong | **totbalar** thong |
| oya noum nge | **o yanom ni** |

**Track B — IPA phones (fine-tuned `wav2vec2-xlsr-53-espeak-cv-ft`)**

| Gold | Model prediction |
|---|---|
| d a o t͡s o t a m t͡ʃ i t i z i ŋ e b e t a ŋ pʰ o m n ə i m o tʰ e k n i | d a o t͡s o t a m t͡ʃ i t i z i ŋ e b **i** t a ŋ **tʰ** o m n ə i m **a** tʰ e k n i |
| m a k b ə k s ə r n ə i k | **n** a k b **a** k s **a** r n **e** k |
| t o t p a l a r tʰ o ŋ | t o t p a l a r tʰ o **m** |
| o j a n o u m ŋ e | **õ** o j a **d a** m |

A few things worth noticing:
- The 3rd example (`totpalar thong`) shows Track B nearly perfect (one phone
  off: `ŋ`→`m`) while Track A gets one letter wrong (`p`→`b`) — both close,
  consistent with their ~21%/~50% error rates.
- The 4th example (`oya noum nge`) is a near-total miss in both tracks — a
  reminder that these are averages, not guarantees, and some short/quiet
  utterances still come out badly wrong.
- Most errors are substitutions of acoustically similar sounds (`p`/`b`,
  `n`/`m`), not wild guesses — the kind of error a human transcriber can spot
  and fix quickly, which is exactly the "drafting aid" use case above.

More examples: full hypothesis-vs-reference dumps for every test utterance
are in `track_b_phoneme/baseline/*_test_hyps.tsv` (Track B) and
`track_a_omniasr/eval_ctc_finetuned/*/transcriptions/` (Track A, gitignored
— regenerate via `track_a_omniasr/eval_ctc.sbatch`).

**Headline finding: fine-tuning helps a lot, in both tracks, every time we
tested it.** With so little data, we didn't trust a single train/test split,
so every fine-tuned number above was cross-validated 6 ways — each of the 6
recordings was held out and scored once, using a model trained only on the
other 5. The result held up in all 6 tests, not just one lucky split.

**What this means practically:**
- **If a system is needed today, the IPA/phoneme model (Track B) is the
  better pick** — its ~21% error rate is in a range that's genuinely useful
  for speeding up transcription and QA work, even though a person still
  needs to check it.
- The romanized model (Track A) is more useful as a starting draft for a
  transcriber to clean up than as something to trust directly.
- **The single biggest thing that would improve these numbers is more
  transcribed recordings.** 22 minutes is enough to show that fine-tuning
  works, but not enough to expect a model that generalizes reliably to new
  speakers or recording sessions. Doubling the data (one or two more
  transcribed sessions) is the highest-leverage next step.

Full numbers, per-recording breakdowns, and caveats: [`prep/RESULTS.md`](./prep/RESULTS.md).
Full project plan and data inventory: [`ASR_PLAN.md`](./ASR_PLAN.md).

---

## Technical overview

Two independent ASR tracks are trained/evaluated from the same 411
time-aligned utterances (~22 minutes of speech across 6 recordings, 2
recording dates), using the two parallel transcription tiers already present
in the ELAN (`.eaf`) files:

- **Track A — Omnilingual ASR (Latin script)** (`track_a_omniasr/`):
  zero-shot, zero-shot in-context, and fine-tuned `omniASR_CTC_300M_v2`
  (Meta's Omnilingual ASR), predicting the romanized transcription tier.
- **Track B — Wav2Vec2 phoneme ASR (IPA)** (`track_b_phoneme/`): zero-shot
  and fine-tuned `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, predicting the IPA
  phonetic transcription tier (tie-bar affricates kept as single phones —
  see `track_b_phoneme/phone_tokenize.py`).

Full plan, data inventory, and environment notes: [`ASR_PLAN.md`](./ASR_PLAN.md).
Full results, per-system tables, and the fine-tune-vs-zero-shot writeup:
[`prep/RESULTS.md`](./prep/RESULTS.md).

### Evaluation methodology

Two evaluation regimes are reported, both session/recording-level (never a
random utterance-level split, since utterances from the same recording share
speaker/topic/recording-condition context):

1. **Fixed split** — one recording held out as dev, one as test, remaining 4
   as train. Fast to iterate on, but each number is a single-recording
   result.
2. **Leave-one-recording-out (LORO) cross-validation** — each of the 6
   recordings is held out once (trained on the other 5), for 6 independent
   fine-tune + eval runs per track. This is the more defensible headline
   number since it's an N-weighted average across all 6 recordings rather
   than one draw — see `prep/RESULTS.md` for the fold-by-fold breakdown and
   how it validates the fixed-split numbers.

Metrics: WER/CER for Track A (romanized text), PER/CER for Track B (IPA
phones, phone-tokenized so tie-bar affricates aren't split).

## Data

Raw recordings, ELAN annotations (`.eaf`), and `ASR.xlsx` metadata are **not**
in this repo — they contain field recordings of speakers of an endangered
language and stay only on `/N/project/CoRSAL/Monpa_ASR` (Indiana University
Big Red 200). This repo holds code, configs, and derived text artifacts
(manifests, split lists, results tables) only — see `.gitignore` for the
full list of what's excluded (raw audio/annotations, model checkpoints,
generated 16kHz clips).

If you have access to `/N/project/CoRSAL/Monpa_ASR`, this repo *is* that
directory (it's a git working tree in-place) — clone/pull here and the raw
data is already alongside it, just gitignored.

## Layout

```
ASR_PLAN.md               full project plan, data inventory, environment/model notes
prep/                      shared data-prep pipeline (both tracks read from this)
├── extract_segments.py    .eaf + .wav -> prep/segments.tsv + prep/clips_wav16k/ (gitignored)
├── make_splits.py         fixed session-level train/dev/test split -> prep/splits/
├── make_loro_folds.py     leave-one-recording-out fold splits -> prep/splits/loro_*
├── score.py                shared WER/CER scoring helpers
├── segments.tsv            utterance table: file, start/end, ipa_text, lat_text, session
├── splits/                 train/dev/test.tsv + loro_<recording>_{train,dev}.tsv
└── RESULTS.md               consolidated results, LORO CV, recommendation writeup

track_a_omniasr/            Omnilingual ASR (Latin script)
├── run_baseline.py         A1/A2 zero-shot + zero-shot-in-context baselines
├── make_manifests.py       fairseq2 manifests for the fixed split
├── make_loro_manifests.py  fairseq2 manifests + asset cards, one per LORO fold
├── configs/                 ctc-finetune / eval configs (fixed split + configs/loro/)
├── *.sbatch                 SLURM job scripts (baseline, fixed finetune+eval, loro_*)
├── baseline/                 A1/A2 result tables + hypothesis dumps
├── a3_ctc_finetuned_{dev,test}.md   A3 fixed-split results
└── a3_ctc_finetuned_loro.md         A3 LORO cross-validated results

track_b_phoneme/            Wav2Vec2 phoneme ASR (IPA)
├── phone_tokenize.py        tie-bar-safe IPA phone tokenizer
├── build_vocab.py            Monpa phone vocab.json (fixed split)
├── run_baseline.py           B1 zero-shot baseline
├── run_finetune.py           B2 fine-tune (fold-parameterized: --train_split/--vocab_dir)
├── run_eval_finetuned.py     B2 eval (fold-parameterized: --out_dir)
├── *.sbatch                   SLURM job scripts (baseline, fixed finetune/eval, loro_*)
├── vocab/, vocab_loro/         phone vocab.json + phone_map.json, fixed + per-fold
├── baseline/                   B1/B2 fixed-split result tables + hypothesis dumps
└── baseline_loro/                per-fold B2 LORO results + b2_finetuned_loro_summary.md
```

Model checkpoints (`checkpoints/`, `checkpoints_loro/`), fairseq2 manifests'
audio-adjacent caches, and generated 16kHz clips are gitignored — large and
reproducible from the raw data + scripts above.
