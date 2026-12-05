#!/bin/bash
# SLURM submit script for the AITA verdict classifier (roberta-base fine-tune),
# re-trained at max-len 512 with extra YTA weighting.
#
# Why this script exists: the default classifier was trained at 256 tokens, so it
# only ever saw the title + the first ~190 words of each post, and it leans NTA.
# This run reads up to 512 tokens (~380 words) and boosts the YTA class weight so
# the body text and the "asshole" signal count for more.
#
# IMPORTANT -- data is NOT delivered by git:
#   The committed data/posts.jsonl is the TRIMMED file (only posts that have
#   explanations, all in the train split -> no val set). The classifier needs the
#   FULL posts.jsonl (~757 MB) with train/val/test splits. GitHub rejects files
#   over 100 MB, so copy it up yourself (once) and point DATA at it below:
#     rsync -avP "D:/MSOE/CSC/NLP Data/processed/posts.jsonl" \
#         user@rosie:~/nlp-AITA-classifier/data/posts_full.jsonl
#   posts_full.jsonl is gitignored, so it will not clash with the trimmed file.
#
# Submit from the repo root:
#     sbatch cluster/train_classifier.sh
# Watch it:
#     squeue --me
#     tail -f out/classifier_<jobid>.log
#
# See cluster/README.md for the full setup (environment, data, offline cache).

# ---- SLURM directives -------------------------------------------------------
#SBATCH --job-name=aita-classifier
#SBATCH --partition=teaching            # Rosie GPU partition (Tesla T4)
#SBATCH --gpus=1                         # Rosie uses --gpus (not --gres=gpu:)
#SBATCH --cpus-per-task=4                # data loading / tokenizing
#SBATCH --mem=32G
#SBATCH --time=08:00:00                  # 512 tokens is ~2x slower than 256; headroom for 3 epochs
#SBATCH --output=out/classifier_%j.log   # %j = job id; stdout+stderr go here

set -euo pipefail

# ---- paths you set (EDIT) ---------------------------------------------------
# The FULL posts.jsonl you rsync'd up (NOT the trimmed data/posts.jsonl in git).
DATA="$SLURM_SUBMIT_DIR/data/posts_full.jsonl"        # EDIT if stored elsewhere

# Your Python environment on the cluster (venv or conda). EDIT to match.
source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
# conda example (comment the line above, use these instead):
# module load miniconda3
# conda activate aita

# ---- HuggingFace cache / offline mode ---------------------------------------
# Compute nodes often have NO internet. Pre-download roberta-base on a login node
# once (see README), point HF_HOME at that cache, and force offline.
export HF_HOME="$SLURM_SUBMIT_DIR/.hf_cache"
# Uncomment the next line ONLY after roberta-base is cached in HF_HOME above:
# export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# ---- run --------------------------------------------------------------------
cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python --version

# --yta-boost 1.5 leans the model toward catching YTA. Try 1.0 (off) up to ~2.0
# and compare precision_yta / recall_yta in the val metrics to pick the best.
# If you hit CUDA out-of-memory on the T4, drop --batch-size to 8.
python model/train.py \
    --data "$DATA" \
    --max-train 60000 \
    --max-eval 8000 \
    --epochs 3 \
    --max-len 512 \
    --batch-size 16 \
    --yta-boost 1.5

echo "Done. Model saved under out/model/ -- copy it back down with rsync/scp."
