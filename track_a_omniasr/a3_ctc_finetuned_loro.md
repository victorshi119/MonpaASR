# A3: omniASR_CTC_300M_v2 fine-tuned (3000 steps/fold), leave-one-recording-out CV

Each row is a separate fine-tune: trained on the other 5 recordings, evaluated
on the held-out one (`prep/make_loro_folds.py`, `track_a_omniasr/configs/loro/`).
ALL row is the N-weighted average across all 6 folds, not a pooled re-score.

| Recording (held out) | N | WER | UER |
|---|---:|---:|---:|
| 20240506_014_01 | 24 | 45.0% | 14.1% |
| 20240506_014_02 | 168 | 52.4% | 16.2% |
| 20241112_022_01 | 33 | 39.2% | 9.7% |
| 20241113_022_01 | 49 | 42.7% | 12.6% |
| 20241120_022_01 | 80 | 50.3% | 14.1% |
| 20241121_022_01 | 55 | 57.1% | 16.8% |
| **ALL (weighted)** | 409 | **49.9%** | **14.8%** |
