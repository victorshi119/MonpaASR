#!/bin/bash
#SBATCH -J monpa_phoneme_eval
#SBATCH -A r01360
#SBATCH --qos=allocated
#SBATCH -p gpu-interactive
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

export HF_HOME=/N/project/CoRSAL/.hf
export TRANSFORMERS_CACHE=$HF_HOME/transformers

cd /N/project/CoRSAL/Monpa_ASR/track_b_phoneme
PY=/N/u/wencshi/BigRed200/.conda/envs/corsal_boro/bin/python

CKPT_DIR=${CKPT_DIR:-checkpoints/wav2vec2-xlsr-53-espeak-cv-ft}
$PY run_eval_finetuned.py --checkpoint_dir "$CKPT_DIR" --split dev
$PY run_eval_finetuned.py --checkpoint_dir "$CKPT_DIR" --split test
