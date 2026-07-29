# MonpaASR

ASR for Monpa (`twm`), two tracks from the same 411 time-aligned utterances:

- **Track A — Omnilingual ASR (Latin script)**: baseline + fine-tune `omniASR_LLM`/`omniASR_CTC` (Meta's Omnilingual ASR) on the romanized transcription tier.
- **Track B — Wav2Vec2 phoneme ASR (IPA)**: baseline + fine-tune `wav2vec2-xlsr-53-espeak-cv-ft` on the IPA transcription tier.

Full plan, data inventory, and environment notes: [`ASR_PLAN.md`](./ASR_PLAN.md).

## Data

Raw recordings, ELAN annotations (`.eaf`), and `ASR.xlsx` metadata are **not** in this repo — they contain field recordings of speakers of an endangered language and stay only on `/N/project/CoRSAL/Monpa_ASR` (Indiana University Big Red 200). This repo holds code, configs, and derived text artifacts (manifests, split lists, results tables) only.

If you have access to `/N/project/CoRSAL/Monpa_ASR`, this repo *is* that directory (it's a git working tree in-place) — clone/pull here and the raw data is already alongside it, just gitignored.

## Layout

```
prep/                    data-prep outputs (segments.tsv, splits/) — clips_wav16k/ itself is gitignored
track_a_omniasr/          Omnilingual ASR configs, manifests, results
track_b_phoneme/          Wav2Vec2 phoneme ASR vocab, training script, results
```
