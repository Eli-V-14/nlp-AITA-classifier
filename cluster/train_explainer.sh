#!/bin/bash
# SLURM submit script for the AITA explanation generator (roadmap stage 6).
#
# This runs model/train_explainer.py as a detached scheduler job, so training
# does not depend on any laptop or interactive session staying open. It is
# written for a generic SLURM + NVIDIA cluster; the lines marked EDIT are the
# ones you set for your cluster (on MSOE's Rosie, check the user docs for the
# partition and module names).
#
# Submit from the repo root:
#     sbatch cluster/train_explainer.sh
# Watch it:
#     squeue --me
#     tail -f out/explainer_<jobid>.log
#
# See cluster/README.md for the full setup (environment, data, offline cache).

# ---- SLURM directives -------------------------------------------------------
#SBATCH --job-name=aita-explainer
#SBATCH --partition=teaching            # Rosie GPU partition (Tesla T4)
#SBATCH --gpus=1                         # Rosie uses --gpus (not --gres=gpu:)
#SBATCH --cpus-per-task=4                # data loading / tokenizing
#SBATCH --mem=32G                        # the join holds ~50k posts in memory
#SBATCH --time=06:00:00                  # T4 is slower than a desktop GPU; headroom for 3 epochs
#SBATCH --output=out/explainer_%j.log    # %j = job id; stdout+stderr go here

set -euo pipefail

# ---- paths you set (EDIT) ---------------------------------------------------
# Where you copied the two data files on the cluster. The Passport is NOT needed
# here -- these are the files you rsync'd up once (see cluster/README.md).
DATA="$SLURM_SUBMIT_DIR/data/posts.jsonl"              # EDIT if stored elsewhere
EXPL="$SLURM_SUBMIT_DIR/data/explanations.jsonl"       # EDIT if stored elsewhere

# Your Python environment on the cluster (venv or conda). EDIT to match.
#   venv example:
source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
#   conda example (comment the line above, use these instead):
# module load miniconda3            # EDIT: your cluster's conda module
# conda activate aita

# If your cluster uses environment modules for CUDA, load them here. EDIT.
# module load cuda/12.4

# ---- HuggingFace cache / offline mode ---------------------------------------
# Compute nodes often have NO internet. Pre-download facebook/bart-base on a
# login node once (see README), point HF_HOME at that cache, and force offline
# so the job never tries to reach huggingface.co.
export HF_HOME="$SLURM_SUBMIT_DIR/.hf_cache"           # EDIT to your cache path
# Uncomment the next line ONLY after the model is cached in HF_HOME above:
# export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false                    # quiet a harmless warning

# ---- run --------------------------------------------------------------------
cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python --version

python model/train_explainer.py \
    --data "$DATA" \
    --explanations "$EXPL" \
    --max-train 40000 \
    --max-eval 2000 \
    --epochs 3

echo "Done. Model saved under out/explainer/ -- copy it back down with rsync/scp."
