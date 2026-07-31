#!/bin/bash
#SBATCH -J monpa_a_loroeval_20240506_014_02
#SBATCH -A r01360
#SBATCH --qos=allocated
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o loro_logs/%x.%j.out
#SBATCH -e loro_logs/%x.%j.err

export XDG_CACHE_HOME=/N/project/CoRSAL/.cache
export HF_HOME=/N/project/CoRSAL/.hf

cd /N/slate/wencshi/omnilingual-asr
PY=/N/slate/wencshi/conda_envs/omniasr_fairseq2/bin/python
export SSL_CERT_FILE=$($PY -c "import certifi; print(certifi.where())")

EVAL_OUTPUT_DIR=/N/project/CoRSAL/Monpa_ASR/track_a_omniasr/eval_ctc_finetuned_loro/20240506_014_02
mkdir -p "$EVAL_OUTPUT_DIR"

$PY -m workflows.recipes.wav2vec2.asr.eval "$EVAL_OUTPUT_DIR" \
  --config-file /N/project/CoRSAL/Monpa_ASR/track_a_omniasr/configs/loro/eval-loro-20240506_014_02.yaml
