# Running the training on a SLURM cluster

This folder has SLURM submit scripts for training on an HPC cluster instead of a
local machine. The big advantage: the job runs under the scheduler, detached from
any laptop or app session, so it will not die if you close your computer.

- `train_explainer.sh` -- the explanation generator (`model/train_explainer.py`).
- `train_classifier.sh` -- the verdict classifier (`model/train.py`), re-trained
  at max-len 512 with extra YTA weighting. **This one needs the FULL posts.jsonl,
  not the trimmed file in git -- see "Training the classifier" below.**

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
   `.sh`). Run this from your own machine with the Passport attached:
   ```bash
   rsync -avP "D:/MSOE/CSC/NLP Data/processed/posts.jsonl"        user@cluster:~/nlp-AITA-classifier/data/
   rsync -avP "D:/MSOE/CSC/NLP Data/processed/explanations.jsonl" user@cluster:~/nlp-AITA-classifier/data/
   ```

4. **Cache the model while you still have internet.** Compute nodes usually
   cannot reach huggingface.co, so download the base model once on a login node
   into the cache the job uses. `bart-base` is for the explainer, `roberta-base`
   for the classifier -- cache whichever you are training (or both):
   ```bash
   export HF_HOME=~/nlp-AITA-classifier/.hf_cache
   python -c "from transformers import AutoModelForSeq2SeqLM, AutoTokenizer; \
     AutoModelForSeq2SeqLM.from_pretrained('facebook/bart-base'); \
     AutoTokenizer.from_pretrained('facebook/bart-base')"
   python -c "from transformers import AutoModelForSequenceClassification, AutoTokenizer; \
     AutoModelForSequenceClassification.from_pretrained('roberta-base'); \
     AutoTokenizer.from_pretrained('roberta-base')"
   ```
   Then uncomment `export TRANSFORMERS_OFFLINE=1` in the `.sh` so the job
   never tries to download anything.

## Submit and watch

From the repo root on the cluster:
```bash
sbatch cluster/train_explainer.sh
squeue --me                       # see it queued / running
tail -f out/explainer_<jobid>.log # follow the training log
```

## Get the model back

When the job finishes, `out/explainer/` holds the trained model. Pull it down:
```bash
rsync -avP user@cluster:~/nlp-AITA-classifier/out/explainer/ ./out/explainer/
```
Then run inference locally with `model/explain.py`.

## Lines to edit in `train_explainer.sh`

Everything marked `EDIT`:
- `--partition` -- your cluster's GPU partition/queue name.
- `DATA` / `EXPL` -- where you put the two data files.
- the environment activation block (venv vs. conda).
- any `module load` lines for CUDA/conda your cluster needs.
- `HF_HOME` -- the cache path from step 4.
- `--time` if 4 hours is not enough (it should be plenty for 3 epochs).

## Training the classifier (512-token retrain)

The default classifier was trained at 256 tokens, so it only saw the title plus
the first ~190 words of each post and leans NTA. `train_classifier.sh` re-trains
it at **512 tokens** (~380 words) with an extra **YTA class-weight boost** so the
body text and the "asshole" signal count for more.

**The data is different from the explainer.** The classifier needs the FULL
`posts.jsonl` (~757 MB) with its train/val/test splits. The `data/posts.jsonl`
committed to git is TRIMMED to only posts that have explanations -- all of which
fall in the `train` split, so it has **no validation set** and will not work for
the classifier. GitHub rejects files over 100 MB, so copy the full file up
yourself (once) under a separate name:

```bash
rsync -avP "D:/MSOE/CSC/NLP Data/processed/posts.jsonl" \
    user@rosie:~/nlp-AITA-classifier/data/posts_full.jsonl
```

`posts_full.jsonl` is gitignored, so it will not clash with the trimmed file the
explainer uses.

Then cache `roberta-base` (step 4 above) and submit:

```bash
sbatch cluster/train_classifier.sh
squeue --me
tail -f out/classifier_<jobid>.log
```

When it finishes, `out/model/` holds the new classifier. Pull it down and run
`model/serve.py` or `model/explain.py` as before:

```bash
rsync -avP user@rosie:~/nlp-AITA-classifier/out/model/ ./out/model/
```

**Tuning the YTA boost.** `train_classifier.sh` passes `--yta-boost 1.5`. Higher
values catch more YTA (better recall) at the cost of more false YTA calls (worse
precision). After a run, compare `precision_yta` / `recall_yta` / `f1_yta` in the
printed val metrics (also saved to `out/model/train_val_metrics.json`) and try
values from 1.0 (off) up to ~2.0 to find the balance you want. If the T4 runs out
of memory, drop `--batch-size` to 8.
