#!/bin/bash
#SBATCH -J monpa_omniasr_ctc_eval
#SBATCH -A r01360
#SBATCH --qos=allocated
#SBATCH -p gpu-interactive
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

export XDG_CACHE_HOME=/N/project/CoRSAL/.cache
export HF_HOME=/N/project/CoRSAL/.hf

cd /N/slate/wencshi/omnilingual-asr
PY=/N/slate/wencshi/conda_envs/omniasr_fairseq2/bin/python
export SSL_CERT_FILE=$($PY -c "import certifi; print(certifi.where())")

OUTPUT_DIR=/N/project/CoRSAL/Monpa_ASR/track_a_omniasr/eval_ctc_finetuned
mkdir -p "$OUTPUT_DIR"

$PY -m workflows.recipes.wav2vec2.asr.eval "$OUTPUT_DIR" \
  --config-file /N/project/CoRSAL/Monpa_ASR/track_a_omniasr/configs/eval-monpa-ctc-finetuned.yaml
