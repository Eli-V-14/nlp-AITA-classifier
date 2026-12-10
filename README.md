# nlp-AITA-classifier

A system that reads an interpersonal conflict story and predicts whether the author is in the wrong, then writes a short argument for that verdict. It is trained on Reddit r/AmItheAsshole posts, the community's final verdict, and the top comments that agree with it.

It has two models:

- **Classifier:** `roberta-base`, fully fine-tuned (no LoRA) to predict **NTA** (Not the A-hole) or **YTA** (You're the A-hole), with the probability of each.
- **Explanation generator:** `facebook/bart-base`, fine-tuned to write the argument for a given verdict, in the style of an agreeing top comment.

`model/serve.py` connects them in a small web app: paste a post, get the verdict, the confidence, and the explanation.

All seven roadmap stages are done: collection, cleaning, labeling, baselines, classifier, explanation generator, and integration. See [FINAL_RESULTS.md](FINAL_RESULTS.md) for the final numbers and [EXPLANATION_EXAMPLES.md](EXPLANATION_EXAMPLES.md) for real outputs of the full system.

## Repository layout

```
preprocess/   cleaning script and the pipeline that builds the labeled dataset (standard library only)
eda/          read-only scripts that explore the raw and processed data
model/        training, baselines, inference, explanation, evaluation, the web app, and the hand-built eval cases
cluster/      SLURM scripts for training both models on an HPC cluster
data/         trimmed training data used for the cluster runs (see "Getting the models and the data")
out/          dataset samples and metric reports (the saved models are not in git)
requirements.txt   Python packages for the model code
```

Write-ups: [PROTOTYPE_RESULTS.md](PROTOTYPE_RESULTS.md) (baselines and full test-set results), [FINAL_RESULTS.md](FINAL_RESULTS.md) (512-token retrain, explanation generator, web app), [EXPLANATION_EXAMPLES.md](EXPLANATION_EXAMPLES.md) (example outputs), and [preprocess/REPORT.md](preprocess/REPORT.md) (dataset statistics).

## Requirements

- **Python 3.12** for the model code. PyTorch has no wheels for Python 3.14 yet, so 3.14 will not work.
- The `preprocess/` and `eda/` scripts use only the standard library and run on any Python 3.
- A CUDA GPU is needed for training (we used a 12 GB consumer NVIDIA GPU locally and a Tesla T4 on the cluster). Inference, explanation, and the web app run fine on CPU.
- Packages are in `requirements.txt`: torch, transformers, datasets, accelerate, scikit-learn, numpy, flask.
- No API keys or outside services are needed. `roberta-base` and `facebook/bart-base` are downloaded from Hugging Face the first time you train.

## Setup

Windows:

```bash
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

macOS or Linux: use `python3.12 -m venv .venv` and replace `.venv/Scripts/python.exe` with `.venv/bin/python` in every command in this README. Install the default `torch` build from pytorch.org instead of the cu124 one if you have no NVIDIA GPU.

## Getting the models and the data

### Trained models

The trained models are too large for git. Download both from the [v1.0 release](https://github.com/Eli-V-14/nlp-AITA-classifier/releases/tag/v1.0):

| File | Size | Unzip so the files end up in |
|---|---|---|
| [model_512.zip](https://github.com/Eli-V-14/nlp-AITA-classifier/releases/download/v1.0/model_512.zip) (classifier) | ~460 MB | `out/model_512/` |
| [explainer.zip](https://github.com/Eli-V-14/nlp-AITA-classifier/releases/download/v1.0/explainer.zip) (explanation generator) | ~517 MB | `out/explainer/` |

`model_512.zip` has the model files at its top level, so unzip it *into* `out/model_512/`. `explainer.zip` already contains an `explainer/` folder, so unzip it *into* `out/`:

```bash
mkdir -p out/model_512
unzip model_512.zip -d out/model_512
unzip explainer.zip -d out
```

Each folder should contain `config.json`, `model.safetensors`, `tokenizer.json`, and `tokenizer_config.json`. With both models in place you can run inference, explanation, and the web app without training anything.

The released classifier is the 512-token retrain. The scripts other than `serve.py` default to `out/model/` (the older 256-token prototype, not released), so pass `--model out/model_512` or `--classifier out/model_512` as shown below.

### Data

- **In git:** `data/posts.jsonl` (24,722 cleaned, labeled posts from the train split) and `data/explanations.jsonl` (50,355 post/agreeing-comment pairs). These are what the explanation generator was trained on. They are enough to train the explainer, but they have no val or test split.
- **Full dataset:** the complete cleaned `posts.jsonl` (373,340 posts with train/val/test splits, about 757 MB) is needed to train the classifier, run the baselines, and evaluate on the test split. It is not hosted. Rebuild it from the raw data:

  1. Download the r/AmItheAsshole posts and comments with the Arctic Shift download tool (https://arctic-shift.photon-reddit.com/download-tool).
  2. Run the pipeline:

     ```bash
     python preprocess/run_all.py --data-dir "<folder with the raw .jsonl files>"
     ```

     or just the cleaning step:

     ```bash
     python preprocess/clean_aita.py --posts <raw posts .jsonl> --comments <raw comments .jsonl> --out <output folder>
     ```

  Pass the result to the scripts with `--data path/to/posts.jsonl`. See `preprocess/README.md` and `preprocess/REPORT.md` for details and statistics.

## Execution

**Verdict and explanation for a new post** (loads both saved models, nothing is retrained):

```bash
.venv/Scripts/python.exe model/explain.py --classifier out/model_512 --text "AITA for eating my roommate's labeled leftovers?"
.venv/Scripts/python.exe model/explain.py --classifier out/model_512 --file my_post.txt
.venv/Scripts/python.exe model/explain.py --verdict YTA --text "..."   # skip the classifier and argue a given side
```

**Verdict only:**

```bash
.venv/Scripts/python.exe model/infer.py --model out/model_512 --text "AITA for skipping my friend's wedding because I can't afford the trip?"
.venv/Scripts/python.exe model/infer.py --model out/model_512 --file my_post.txt
echo "WIBTA if I reported my coworker for taking credit for my work?" | .venv/Scripts/python.exe model/infer.py --model out/model_512
```

You can also open `test_model.ipynb` with the `.venv` kernel to click through predictions in a notebook. It has example posts, a cell to type your own, and a batch run over the hand-built cases.

**Evaluate** (test split metrics, rebalanced test set, and the 13 hand-built cases in `model/eval_cases.jsonl`; needs the full dataset):

```bash
.venv/Scripts/python.exe model/evaluate.py --model out/model_512 --data path/to/posts.jsonl --max-test 8000
```

**Baselines** (majority class, TF-IDF with logistic regression, TF-IDF with naive Bayes, and 5-fold cross-validation; needs the full dataset):

```bash
.venv/Scripts/python.exe model/baselines.py --data path/to/posts.jsonl --max-train 60000 --max-test 8000
```

**Train the classifier** (needs the full dataset):

```bash
.venv/Scripts/python.exe model/train.py --data path/to/posts.jsonl --max-train 60000 --max-eval 8000 --epochs 3
```

The released classifier was trained with `roberta-base`, full fine-tune, a random 60,000-post subset of the train split, 3 epochs, batch size 16, learning rate 2e-5, max length 512 tokens, and class weights of 0.670 for NTA and 2.954 for YTA (inverse frequency times a 1.5 YTA boost), on a Tesla T4 with fp16. Add `--max-train 500 --max-eval 200 --epochs 1` for a quick smoke test.

**Train the explanation generator** (works with the data in `data/`):

```bash
.venv/Scripts/python.exe model/train_explainer.py --data data/posts.jsonl --explanations data/explanations.jsonl
```

It was trained with `facebook/bart-base` on 40,000 pairs (2,000 held out), 3 epochs, batch size 8, learning rate 3e-5, max source 512 tokens, max target 200 tokens, and a minimum comment score of 1. `cluster/README.md` covers running both training jobs on a SLURM cluster.

## Running the web UI

`model/serve.py` is a small local web app that puts the whole system in the browser: you paste a post, it predicts the verdict with the classifier and writes the argument for that verdict with the explanation generator. It is the same `classifier -> generator` pipeline as `model/explain.py`, just with a page around it.

**Prerequisites.** Both models must be in place: the classifier in `out/model_512/` and the explanation generator in `out/explainer/` (see "Getting the models and the data" above). `flask` is in `requirements.txt`.

**Start the server:**

```bash
.venv/Scripts/python.exe model/serve.py
```

It loads both models once (this takes a few seconds), then prints the address. Open it in a browser:

```
http://127.0.0.1:5000
```

Paste a post, click **Get verdict** (or press Ctrl+Enter), and the verdict, class probabilities, and explanation appear below. The dropdown lets you force a side (NTA or YTA) to see the argument for the other verdict; when a side is forced the classifier is skipped, so no probabilities are shown.

**Options:**

```bash
.venv/Scripts/python.exe model/serve.py --port 8000                 # use a different port
.venv/Scripts/python.exe model/serve.py --classifier out/model      # use a different classifier
.venv/Scripts/python.exe model/serve.py --host 0.0.0.0              # reachable from other devices on your network
```

By default the server binds to `127.0.0.1`, so it is only reachable from your own machine. Use `--host 0.0.0.0` only on a trusted network: it exposes the app to anyone who can reach your IP, and this is a development server (Flask's built-in one), not meant for public deployment. Stop the server with Ctrl+C.

## Example inputs and outputs

Input:

```bash
python model/explain.py --classifier out/model_512 --text "AITA for refusing to give up my paid-for airplane seat so a family could sit together? I booked and paid extra for a window seat months ago. At boarding a mom asked me to move to a middle seat in the back so her kids could sit together. I said no."
```

Output (verdict, probabilities, explanation):

```
Verdict: NTA   (you are NOT the asshole)
Probabilities: {'NTA': ..., 'YTA': ...}

Explanation:
Not the asshole. You booked and paid extra for a window seat. If you don't want to give up your seat, don't.

Note: this reflects how the r/AmItheAsshole community would likely vote, not an objective or moral judgement of the situation.
```

More real outputs, including one the system gets wrong, are in [EXPLANATION_EXAMPLES.md](EXPLANATION_EXAMPLES.md). The exact probabilities and wording vary slightly between machines and classifier versions.

**How to read the output.** The verdict is the class with the higher probability. The two probabilities add up to 1 and show how confident the model is. A split close to 0.5 and 0.5 means the model is unsure, which is common for ambiguous stories. The explanation is generated to argue for the predicted verdict; it is not the reason the classifier chose it. The note at the bottom is a reminder that the label is a prediction of the Reddit vote.

## Results

**Classifier, natural test set** (8,000 random posts from the test split, 256-token prototype):

| Model | Accuracy | Macro-F1 | YTA-F1 |
|---|---:|---:|---:|
| Majority (all NTA) | 0.815 | 0.449 | 0.000 |
| TF-IDF + Naive Bayes | 0.815 | 0.452 | 0.005 |
| TF-IDF + Logistic Regression | 0.703 | 0.584 | 0.362 |
| roberta-base (fine-tuned, 256 tokens) | 0.735 | 0.622 | 0.416 |

On a rebalanced 50/50 test set (2,966 posts) the prototype gets 0.642 accuracy and 0.635 macro-F1, and it gets 12 of the 13 hand-built cases right. Macro-F1 is our main metric because the majority baseline wins on accuracy only by predicting NTA for almost everything.

**Classifier, 256 vs. 512 tokens** (validation split):

| Metric | Prototype (256 tokens) | Released (512 tokens, YTA boost x1.5) |
|---|---:|---:|
| Accuracy | 0.735 | 0.697 |
| Macro-F1 | 0.626 | 0.605 |
| YTA-F1 | 0.424 | 0.413 |
| YTA precision | 0.360 | 0.326 |
| YTA recall | 0.516 | 0.564 |

The longer window and heavier YTA weight catch more YTA posts but make more false YTA calls, so macro-F1 dropped slightly. Weighting moves the model along the precision/recall trade-off without getting past the imbalance.

**Explanation generator:** validation loss 2.94 (sequence-to-sequence cross-entropy; there is no accuracy for generated text). The explanations are fluent and on topic but shallow, and they get generic or circular on harder posts.

The full numbers are in `out/eval_report.json`, `out/baseline_report.json`, [PROTOTYPE_RESULTS.md](PROTOTYPE_RESULTS.md), and [FINAL_RESULTS.md](FINAL_RESULTS.md).

## Known limitations

- **Two labels.** The subreddit's five verdicts are folded into NTA and YTA (NAH goes to NTA, ESH goes to YTA, and INFO and Too Close to Call posts are dropped).
- **Class imbalance.** About 76% of the posts are NTA. Training uses class weights, but YTA precision is still low (0.33 for the released model), so many YTA calls are wrong.
- **Noisy labels.** The label is a Reddit vote. It reflects that community's norms and not an objective judgement.
- **Shallow explanations.** The BART generator learned the form of an AITA comment, not deep reasoning. It can repeat the post back or argue weakly. It also argues for whatever verdict it is given, right or wrong.
- **Long posts.** The classifier reads the first 512 tokens of a post, so the end of a very long story is ignored.
- **Subset training.** The classifier is trained on 60,000 of the 298,672 training posts, with fixed settings and no hyperparameter search.
- **Test sample.** Evaluation uses a random 8,000-post sample of the 37,334-post test split, and the hand-built cases are only 13 examples.
- **Comment gap.** The comments we downloaded stop in March 2019 while the posts run to June 2022. The validation and test posts have labels but no comment-based vote counts or explanation targets, so the explainer was trained only on older posts.
- **Explicit language.** The data comes from Reddit and contains explicit language, and the generated explanations can too.
- **System paths.** The setup commands assume Windows; on other systems use the path changes described in Setup. Pass the dataset location with `--data`.

## Reproducing the numbers

`model/evaluate.py` writes `out/eval_report.json` and `model/baselines.py` writes `out/baseline_report.json`. Each training run saves its settings and validation metrics to `train_val_metrics.json` inside the model folder. Data sampling uses a fixed random seed (13), so the same posts are picked each run. The dataset statistics are in `preprocess/REPORT.md`.
