# Running the training on a SLURM cluster

This folder has a SLURM submit script for training the explanation generator
(`model/train_explainer.py`) on an HPC cluster instead of a local machine. The
big advantage: the job runs under the scheduler, detached from any laptop or
app session, so it will not die if you close your computer.

The same approach works for the classifier (`model/train.py`) -- just swap the
command at the bottom of the `.sbatch` file.

## What runs where

- The **Passport HDD is not used on the cluster.** It is only the source you
  copy the two data files from. Once they are on cluster storage, the job reads
  them from there and the HDD can stay home.
- The job reads `posts.jsonl` and `explanations.jsonl` from cluster disk and
  writes the trained model to `out/explainer/`, which you copy back down.

## One-time setup on the cluster

1. **Get the code there.** Clone this repo (after you push), or copy it up:
   ```bash
   git clone <your repo url>
   cd nlp-AITA-classifier
   ```

2. **Make a Python environment and install deps.** Install the `torch` build
   that matches the cluster's CUDA version (check the cluster docs -- it may not
   be cu124 like the local setup).
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install torch                      # use the cluster's recommended CUDA build
   pip install -r requirements.txt
   ```

3. **Copy the data up** into `data/` (or edit the `DATA`/`EXPL` paths in the
   `.sbatch`). Run this from your own machine with the Passport attached:
   ```bash
   rsync -avP "D:/MSOE/CSC/NLP Data/processed/posts.jsonl"        user@cluster:~/nlp-AITA-classifier/data/
   rsync -avP "D:/MSOE/CSC/NLP Data/processed/explanations.jsonl" user@cluster:~/nlp-AITA-classifier/data/
   ```

4. **Cache the model while you still have internet.** Compute nodes usually
   cannot reach huggingface.co, so download `facebook/bart-base` once on a login
   node into the cache the job uses:
   ```bash
   export HF_HOME=~/nlp-AITA-classifier/.hf_cache
   python -c "from transformers import AutoModelForSeq2SeqLM, AutoTokenizer; \
     AutoModelForSeq2SeqLM.from_pretrained('facebook/bart-base'); \
     AutoTokenizer.from_pretrained('facebook/bart-base')"
   ```
   Then uncomment `export TRANSFORMERS_OFFLINE=1` in the `.sbatch` so the job
   never tries to download anything.

## Submit and watch

From the repo root on the cluster:
```bash
sbatch cluster/train_explainer.sbatch
squeue --me                       # see it queued / running
tail -f out/explainer_<jobid>.log # follow the training log
```

## Get the model back

When the job finishes, `out/explainer/` holds the trained model. Pull it down:
```bash
rsync -avP user@cluster:~/nlp-AITA-classifier/out/explainer/ ./out/explainer/
```
Then run inference locally with `model/explain.py`.

## Lines to edit in `train_explainer.sbatch`

Everything marked `EDIT`:
- `--partition` -- your cluster's GPU partition/queue name.
- `DATA` / `EXPL` -- where you put the two data files.
- the environment activation block (venv vs. conda).
- any `module load` lines for CUDA/conda your cluster needs.
- `HF_HOME` -- the cache path from step 4.
- `--time` if 4 hours is not enough (it should be plenty for 3 epochs).
