# Monpa (twm) ASR Plan — Omnilingual ASR (Latin) + Wav2Vec2 Phoneme ASR (IPA)

Directory: `/N/project/CoRSAL/Monpa_ASR`
Last surveyed: 2026-07-29

---

## 1. Current data inventory

### 1.1 Raw files present

| File | Type | Notes |
|---|---|---|
| `20240506_014_01.{wav,eaf,pfsx,flextext}` | session 014 | only file with a `.flextext` export |
| `20240506_014_02.{wav,eaf,pfsx}` | session 014 | largest recording |
| `20241112_022_01.{wav,eaf,pfsx}` | session 022 | |
| `20241113_022_01.{wav,eaf,pfsx}` | session 022 | |
| `20241120_022_01.{wav,eaf,pfsx}` | session 022 | no Hindi gloss tier populated |
| `20241121_022_01.{wav,eaf,pfsx}` | session 022 | has an empty unused `B_*` tier group |
| `ASR.xlsx` | metadata | `Audio_Info` sheet (per-recording transcribed/translated status + duration) and `Latin_symbols` sheet (13-row IPA→Latin mapping table) |

`.eaf` = ELAN annotation (XML), `.pfsx` = ELAN preference file (not needed for ASR), `.flextext` = FLEx export (only for `014_01`, not needed for ASR training but useful for morpheme-level QA later).

### 1.2 Audio

- **6 recordings**, mono, 44.1 kHz, mix of `PCM_16` and 32-bit `FLOAT` subtypes.
- **Total raw audio: ~55.0 min (0.92 hr)**.
- All 6 are marked `Transcribed_fully = Y` in `ASR.xlsx`; only the first 4 are marked `Translated = Y`.

### 1.3 Transcriptions (from the `.eaf` files)

Every recording has a consistent ELAN tier structure per session prefix (`014_`/`022_`):

- `<prefix>_Transcription-txt-twm` — **phonetic/IPA transcription** (contains real IPA symbols and tie-bars: `ʈ ɖ t͡s t͡ʃ d͡ʒ ʃ ʒ j ŋ ɲ ə ...`). This is the target for **Track B (phoneme ASR)**.
- `<prefix>_Transcription-txt-twm-lat` — **Latin/romanized transcription**, time-aligned 1:1 with the tier above (e.g. `t͡ʃ→ch`, `ʃ→sh`, `ŋ→ng`, `ə→a`). This is the target for **Track A (Omnilingual ASR, Latin script)**.
- `<prefix>_Translation-gls-en` / `-gls-hi` — English/Hindi free glosses (not needed for ASR, useful later for a speech-to-text-translation task).
- `<prefix>_Participant-note-en` — speaker/participant notes.

`ASR.xlsx`'s `Latin_symbols` sheet already documents the IPA→Latin convention used by the transcribers — use it to sanity-check the romanization is systematic before building vocabularies.

**Segment counts and annotated duration** (summed per-utterance span from ELAN time slots on the main transcription tier):

| Recording | Utterances | Annotated speech |
|---|---:|---:|
| 20240506_014_01 | 24 | 0.92 min |
| 20240506_014_02 | 170 | 8.52 min |
| 20241112_022_01 | 33 | 1.75 min |
| 20241113_022_01 | 49 | 2.29 min |
| 20241120_022_01 | 80 | 4.67 min |
| 20241121_022_01 | 55 | 3.96 min |
| **Total** | **411** | **22.1 min (0.37 hr)** |

(`ASR.xlsx`'s `Audio_Info.Time` column reports ~40 min per recording session span including inter-utterance silence — the 22.1 min figure above is the actual sum of transcribed speech and is the more relevant number for ASR training/eval, since CTC/seq2seq training operates on the utterance clips, not the silence between them.)

### 1.4 Bottom line on data size

**This is a very small dataset — 411 utterance pairs, ~22 minutes of transcribed speech, from only 6 sessions / 2 recording dates.** It is enough to (a) build a meaningful baseline evaluation set and (b) run a small pilot fine-tune, but not enough to expect a robust, generalizing model from training alone. The plan below is written with that constraint front and center: prioritize getting clean baselines first, treat fine-tuning as a pilot with a session-level (not random) split, and flag that more recordings/sessions are the highest-leverage next step.

---

## 2. Environment inventory (what's already on this machine)

| Env | Path | Status | Use for |
|---|---|---|---|
| `omniasr_fairseq2` | `/N/slate/wencshi/conda_envs/omniasr_fairseq2` | **Working.** torch 2.8.0+cu128, fairseq2 0.6, fairseq2n 0.6, `omnilingual-asr` 0.2.0 | Omnilingual ASR inference **and** fine-tuning (Track A) |
| `omniasr` | `/N/slate/wencshi/conda_envs/omniasr` | **Broken** — torch 2.10.0 vs fairseq2n built for CUDA-12.8 torch 2.8.0 → import error | Do not use; fix by reinstalling fairseq2n or downgrading torch, or just ignore in favor of `omniasr_fairseq2` |
| `corsal_boro` | `/N/u/wencshi/BigRed200/.conda/envs/corsal_boro` | Has torch 2.7.1 (cu12.6), transformers 4.53.2, librosa, soundfile. Missing `jiwer`/`datasets`/`accelerate`/`evaluate` (need `pip install`) | Closest existing env for Track B (HF Wav2Vec2 phoneme CTC); needs a few packages added, or clone into a fresh `monpa_asr` env |
| `transcriber` | `/N/slate/wencshi/conda_envs/transcriber` | soundfile, librosa, torch 2.8.0 **CPU-only**, transformers 4.57.6 | Fine for audio inspection/preprocessing scripts, not for GPU training |
| system `/usr/bin/python3` | — | Has `transformers` (tokenizer-only, no torch) and `openpyxl`; no torch/soundfile | Fine for quick XML/xlsx parsing only |

**Local repo clone**: `/N/slate/wencshi/omnilingual-asr` — an editable checkout of the `omnilingual-asr` GitHub repo. This has the actual training recipes under `workflows/recipes/wav2vec2/asr/configs/`, including **`ctc-finetune-guarani.yaml`** — a config written for a previous low-resource fine-tune (Guarani, for the Jopara project). This is the template to copy for Monpa.

**HPC / SLURM**: Big Red 200, account `r01360`, GPU partitions `gpu` (up to 2 days), `gpu-debug`/`gpu-interactive` (1h/4h, for quick iteration). `/N/project/CoRSAL/Boro_IW2V_exp/pretrain_base.sbatch` is a usable sbatch template (module load, conda activate, `srun`).

### Model identifiers confirmed to exist

- Omnilingual ASR v2 model registry (`omnilingual_asr/cards/models/rc_models_v2.yaml`): `omniASR_CTC_{300M,1B,3B,7B}_v2`, `omniASR_LLM_{300M,1B,3B,7B}_v2`, `omniASR_LLM_Unlimited_{300M,1B,3B,7B}_v2`. **`omniASR_LLM_7B_v2` is the exact card name for "ASR-LLM-7B-v2".**
- `omniASR_LLM_7B_ZS` — a separate zero-shot **in-context-learning** model, meant precisely for languages the model wasn't trained on: give it 1–10 (audio, transcript) example pairs and it conditions on them at inference time, no training needed.
- **Monpa (`twm`) is not in Omnilingual ASR's supported-language benchmark list** (checked all 1684 entries in `per_language_results_table_7B_llm_asr.csv` — no `twm_*` or Monpa entry, and no `twm` in `lang_ids.py`). So Monpa is effectively an **unseen language** for this model family. That directly motivates using `omniASR_LLM_7B_ZS` with in-context examples as the strongest zero-training baseline, not just plain `omniASR_LLM_7B_v2`.
- Nearby genealogical proxies exist in the lang table (`bod_Tibt` Standard Tibetan, `dzo_Tibt` Dzongkha) but both are Tibetan-script codes, which doesn't match our Latin-script target — only worth an optional ablation, not a primary approach.
- For phoneme ASR, the standard pretrained model is **`facebook/wav2vec2-xlsr-53-espeak-cv-ft`** (HF `transformers`, `Wav2Vec2ForCTC` + `Wav2Vec2PhonemeCTCTokenizer`) — multilingual, CTC over an espeak-derived IPA phone inventory. This is the "best pretrained model" for Track B's baseline.
- Precedent for fine-tuning: `/N/project/CoRSAL/ASR_models/{dis,lmk}` are prior CoRSAL HF `Wav2Vec2ForCTC` fine-tunes (Dimasa, Lamkang) both built from base **`facebook/wav2vec2-large-xlsr-53`** with a character-level vocab built from the training transcripts. Track B's fine-tune should follow this exact recipe, but starting from `facebook/wav2vec2-xlsr-53-espeak-cv-ft` instead (same backbone, but already CTC-headed for phones) and a **phone-level** vocab instead of a character-level one.

---

## 3. Two-track plan

```
Monpa_ASR/
├── ASR_PLAN.md                  (this file)
├── prep/                        NEW — shared data-prep outputs
│   ├── segments.tsv             one row per utterance: file, start, end, ipa_text, lat_text
│   ├── clips_wav16k/            one 16kHz mono wav per utterance
│   └── splits/{train,dev,test}.tsv   session-level split (see §4)
├── track_a_omniasr/              NEW — Latin-script / Omnilingual ASR
│   ├── baseline/                 zero-shot + zero-shot-in-context results
│   ├── manifests/                fairseq2 manifest-backend train/dev manifests
│   ├── configs/                  copied+edited ctc-finetune-guarani.yaml → monpa
│   └── checkpoints/
└── track_b_phoneme/               NEW — IPA / Wav2Vec2 phoneme ASR
    ├── baseline/                  zero-shot espeak-cv-ft results
    ├── vocab/                     Monpa IPA phone vocab.json
    └── checkpoints/
```

### 4. Shared step 0: data prep (do this once, feeds both tracks)

1. **Extract utterance clips.** For every `.eaf`, walk the main `*_Transcription-txt-twm` tier's `ALIGNABLE_ANNOTATION`s, use the paired `*_Transcription-txt-twm-lat` (same `ANNOTATION_ID` parent link) to get the Latin text, slice the matching `.wav` at each `(start_ms, end_ms)`, resample to 16 kHz mono PCM16 (`torchaudio`/`librosa`/`soundfile`, whichever env you're in — `transcriber` env is sufficient for this step, no GPU needed). Write everything to `prep/segments.tsv` (`utt_id, file, start_ms, end_ms, ipa_text, lat_text, session`) and `prep/clips_wav16k/`.
2. **Text normalization.**
   - Latin tier: lowercase, strip stray punctuation, collapse whitespace. Keep as plain words (Omnilingual ASR's tokenizer handles subwording).
   - IPA tier: **do not split by raw Unicode codepoint** — the tie-bar affricates (`t͡s`, `t͡ʃ`, `d͡ʒ`) must stay single phones, or the CTC vocab will conflate `t͡ʃ` with a sequence of `t`+`ʃ`. Build the phone inventory by tokenizing on whitespace-delimited phones/words first, then splitting each word into phones using a small regex that matches the tie-bar clusters as one unit (or simpler: derive the phone set directly from the 13-row `Latin_symbols` sheet plus any additional symbols not covered there, and confirm coverage against the actual data before building `vocab.json`).
3. **Split strategy — session-level, not random.** With only 6 recordings (2 dates) and 411 utterances, a random utterance-level split leaks near-duplicate speaker/topic/session context between train and eval and will overstate results. Recommended: hold out **one full recording per session-date** for dev/test (e.g., `20241121_022_01` as test, `20241113_022_01` as dev, remaining 4 recordings as train — adjust once you look at which recordings best represent the range of content/speaker); report results per held-out recording, not just pooled, since 6 sessions is really a leave-few-out regime. Given the total data size, also consider reporting **leave-one-recording-out** cross-validated numbers as the headline metric rather than a single fixed split — more robust with this little data, and it's cheap since fine-tune runs are minutes long, not hours.

### 5. Track A — Omnilingual ASR (Latin script)

**Env:** `omniasr_fairseq2`.

**A1. Baseline — zero-shot, no conditioning**
```python
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
pipeline = ASRInferencePipeline(model_card="omniASR_LLM_7B_v2")
transcriptions = pipeline.transcribe(clip_paths, batch_size=8)
```
Run over the full dev/test clip set, score against `lat_text` with WER + CER (`jiwer`).

**A2. Baseline — zero-shot with in-context examples (expected best "no-training" result)**
```python
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline, ContextExample
pipeline = ASRInferencePipeline(model_card="omniASR_LLM_7B_ZS")
context_examples = [ContextExample(p, t) for p, t in train_pairs[:10]]  # up to 10 examples
transcriptions = pipeline.transcribe_with_context(
    test_clip_paths, context_examples=[context_examples] * len(test_clip_paths), batch_size=4
)
```
This is the model family's purpose-built mechanism for unseen languages like Monpa — this should be the headline "best pretrained model" baseline number, not A1.

**A3. Fine-tune `omniASR_CTC_300M_v2` on Monpa (Latin).** The repo's own docs (§ "Training Strategies") note that fine-tuning the *smaller* CTC checkpoint on a low-resource language is often competitive with the 7B LLM model, and is far cheaper — appropriate given only 22 min of data.
- Copy `/N/slate/wencshi/omnilingual-asr/workflows/recipes/wav2vec2/asr/configs/ctc-finetune-guarani.yaml` → `track_a_omniasr/configs/ctc-finetune-monpa.yaml`, point `dataset.name`/manifest paths at `track_a_omniasr/manifests/` (built from `prep/splits/`), keep `model.name: omniASR_CTC_300M_v2`, `lr: 1e-05`.
- Given 22 min total, drop `regime.num_steps` from the recipe's default 5000 way down (e.g. start at 300–500 steps with frequent eval, watch dev WER for overfitting — with this little data the model will start memorizing quickly) and validate/checkpoint more frequently than every 500 steps.
- Run: `python -m workflows.recipes.wav2vec2.asr $OUTPUT_DIR --config-file track_a_omniasr/configs/ctc-finetune-monpa.yaml` from inside the `omnilingual-asr` repo checkout, via an sbatch on the `gpu` (or `gpu-debug` for the first smoke test) partition.

### 6. Track B — Wav2Vec2 phoneme ASR (IPA)

**Env:** needs a working torch+transformers+soundfile+jiwer+datasets+accelerate stack — either patch `corsal_boro` (`pip install jiwer datasets accelerate evaluate`) or clone a fresh `monpa_asr` env; decide once you know whether `corsal_boro` is shared/actively used by others.

**B1. Baseline — zero-shot `facebook/wav2vec2-xlsr-53-espeak-cv-ft`**
```python
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import soundfile as sf, torch

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-xlsr-53-espeak-cv-ft")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-xlsr-53-espeak-cv-ft").eval()

audio, sr = sf.read(clip_path)  # already 16kHz mono from prep step
inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
phones = processor.batch_decode(torch.argmax(logits, dim=-1))
```
Score against `ipa_text` with **phone error rate (PER)** — align by phone token, not raw character, given the tie-bar issue in §4.2. `jiwer` works if you space-join phones on both sides before scoring.

**B2. Fine-tune, following the `dis`/`lmk` precedent exactly, but IPA-headed**
- Base model: `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (phoneme-pretrained, better starting point than plain `wav2vec2-large-xlsr-53` for this target) — or `wav2vec2-large-xlsr-53` if you want to compare against the exact recipe used for `dis`/`lmk`. Worth running both given how cheap 22 min of data is to iterate on.
- Build `vocab.json` from the actual Monpa phone inventory (§4.2), following the `dis`/`lmk` format: `{"[PAD]":0-ish, "[UNK]":..., phone: id, ...}` with `|` as the word-delimiter token.
- Standard HF `Wav2Vec2ForCTC` fine-tune loop (`Trainer` + `DataCollatorCTCWithPadding`, CTC loss) — same shape as the existing `dis`/`lmk` training that produced `/N/project/CoRSAL/ASR_models/{dis,lmk}`; check if the script that produced those checkpoints still exists somewhere in this account and reuse it directly rather than rewriting from scratch (grep `~/` and other project dirs for a `train_ctc.py`/`run_asr.py`-style script referencing `Wav2Vec2ForCTC` before writing a new one).
- With 22 min total, expect to freeze the feature extractor (`model.freeze_feature_extractor()`), use a small effective batch, low LR (`1e-5`–`3e-5`), few epochs (watch dev PER, stop early), and treat this explicitly as a pilot run, same caveat as Track A.

### 7. Evaluation & reporting

For every baseline and fine-tuned checkpoint, report on the held-out recording(s) from §4.3:
- Track A: WER and CER against `lat_text`.
- Track B: PER (phone-level) and CER against `ipa_text`.
- Report per-recording numbers, not just pooled — with 6 sessions, one noisy/atypical recording can swing a pooled average a lot.
- Keep a running results table (e.g. `prep/RESULTS.md` or a sheet in `ASR.xlsx`) so baseline vs. fine-tuned vs. leave-one-out variance is visible at a glance.

### 8. Caveats / honest expectations

- **22 minutes / 411 utterances is not enough to train a general-purpose Monpa ASR model.** Treat the fine-tuning runs in §5/§6 as pilots that establish whether fine-tuning helps at all over the zero-shot baselines, and by how much — not as a path to a deployable model on their own.
- Because Monpa is unseen by Omnilingual ASR, A2 (zero-shot in-context) is likely to be a stronger and more honest "best pretrained model" number than A1; report both so it's clear which is which.
- The single highest-leverage next step outside this plan's scope is **collecting more transcribed sessions** — even doubling to ~45 min from a 7th/8th recording would materially change what's achievable from fine-tuning.
- Watch out for the 3 `FLOAT`-subtype wav files during preprocessing — confirm your resampling code path handles 32-bit float PCM correctly (it silently failed under Python's stdlib `wave` module during this survey; `soundfile`/`torchaudio` handle it fine).

---

## 9. Checklist

- [x] Data prep: extract 411 utterance clips + aligned IPA/Latin text → `prep/segments.tsv`, `prep/clips_wav16k/`
- [x] Decide + freeze session-level train/dev/test split → `prep/splits/`
- [x] Track A1: `omniASR_LLM_7B_v2` zero-shot baseline (WER/CER)
- [x] Track A2: `omniASR_LLM_7B_ZS` zero-shot in-context baseline (WER/CER)
- [x] Track A3: fine-tune `omniASR_CTC_300M_v2` (from `ctc-finetune-guarani.yaml` template), eval
- [x] Track B1: `wav2vec2-xlsr-53-espeak-cv-ft` zero-shot baseline (PER/CER)
- [x] Track B2: build Monpa IPA `vocab.json`, fine-tune `Wav2Vec2ForCTC`, eval
- [x] Consolidate results table across all 4 systems + both baselines → `prep/RESULTS.md`
- [x] Write up recommendation: is fine-tuning worth it here, or is zero-shot in-context (A2) the more reliable near-term system? → `prep/RESULTS.md`
