#!/bin/bash
#SBATCH -J monpa_b_loro_20240506_014_02
#SBATCH -A r01360
#SBATCH --qos=allocated
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o loro_logs/%x.%j.out
#SBATCH -e loro_logs/%x.%j.err

export HF_HOME=/N/project/CoRSAL/.hf
export TRANSFORMERS_CACHE=$HF_HOME/transformers

cd /N/project/CoRSAL/Monpa_ASR/track_b_phoneme
PY=/N/u/wencshi/BigRed200/.conda/envs/corsal_boro/bin/python

BASE_MODEL=facebook/wav2vec2-xlsr-53-espeak-cv-ft
OUT_DIR=checkpoints_loro/20240506_014_02
$PY run_finetune.py --base_model "$BASE_MODEL" --output_dir "$OUT_DIR" \
  --train_split loro_20240506_014_02_train --dev_split loro_20240506_014_02_dev --vocab_dir vocab_loro/20240506_014_02

CKPT_DIR="$OUT_DIR/$(basename "$BASE_MODEL")"
$PY run_eval_finetuned.py --checkpoint_dir "$CKPT_DIR" --split loro_20240506_014_02_dev --out_dir baseline_loro
