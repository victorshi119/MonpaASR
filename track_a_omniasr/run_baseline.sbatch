#!/bin/bash
#SBATCH -J monpa_omniasr_baseline
#SBATCH -A r01360
#SBATCH --qos=allocated
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err

export XDG_CACHE_HOME=/N/project/CoRSAL/.cache
export HF_HOME=/N/project/CoRSAL/.hf

cd /N/project/CoRSAL/Monpa_ASR/track_a_omniasr
PY=/N/slate/wencshi/conda_envs/omniasr_fairseq2/bin/python
# Compute nodes on this cluster lack a usable system CA bundle (checkpoint
# downloads fail with CERTIFICATE_VERIFY_FAILED); point at the conda env's
# own certifi bundle, which is on shared storage and always present.
export SSL_CERT_FILE=$($PY -c "import certifi; print(certifi.where())")

$PY run_baseline.py --split dev
$PY run_baseline.py --split test
