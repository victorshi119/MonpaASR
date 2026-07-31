# B2: fine-tuned wav2vec2-xlsr-53-espeak-cv-ft, leave-one-recording-out CV

Each row is a separate fine-tune: trained on the other 5 recordings (own
phone vocab rebuilt per fold, `track_b_phoneme/vocab_loro/<recording>/`),
evaluated on the held-out one. Per-fold detail in the sibling
`b2_finetuned_wav2vec2-xlsr-53-espeak-cv-ft_loro_<recording>_dev.md` files.
ALL row is the N-weighted average across all 6 folds, not a pooled re-score.

| Recording (held out) | N | PER | CER |
|---|---:|---:|---:|
| 20240506_014_01 | 24 | 18.5% | 12.8% |
| 20240506_014_02 | 159 | 25.1% | 17.1% |
| 20241112_022_01 | 33 | 13.1% | 8.6% |
| 20241113_022_01 | 49 | 19.4% | 15.1% |
| 20241120_022_01 | 80 | 17.7% | 13.2% |
| 20241121_022_01 | 55 | 22.3% | 16.4% |
| **ALL (weighted)** | 400 | **21.2%** | **15.0%** |
