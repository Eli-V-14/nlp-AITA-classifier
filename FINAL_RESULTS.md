# Final Results

Results that postdate [PROTOTYPE_RESULTS.md](PROTOTYPE_RESULTS.md): the completed
explanation generator (stage 6) and integration (stage 7), and the 512-token
classifier retrain. For the data stats, baselines, the 256-prototype's full
**test-set** metrics, confusion matrix, and the 13 hand-built cases, see
`PROTOTYPE_RESULTS.md` and `out/eval_report.json` (both in git).

## Roadmap status (all 7 stages now complete)

| Stage | Status | Where |
|---|---|---|
| 1. Collection | done | raw Reddit (Arctic Shift) dumps |
| 2. Cleaning | done | `preprocess/clean_aita.py` |
| 3. Labeling (flair → NTA/YTA) | done | `preprocess/clean_aita.py` |
| 4. Baselines (majority + TF-IDF LogReg/NB) | done | `model/baselines.py` |
| 5. Classifier (fine-tune RoBERTa-base) | done | `model/train.py` |
| 6. Explanation generator (BART) | **done** | `model/train_explainer.py`, `out/explainer/` |
| 7. Integration (verdict + explanation web UI) | **done** | `model/serve.py`, `model/explain.py` |

## Classifier: prototype vs. 512-token retrain

Both rows are the **validation split** (same split → fair comparison).

| Metric | Prototype (256 tok, base weighting) | Final (512 tok, YTA boost ×1.5) |
|---|---:|---:|
| Accuracy | 0.735 | 0.697 |
| Macro-F1 | 0.626 | 0.605 |
| YTA-F1 | 0.424 | 0.413 |
| YTA precision | 0.360 | 0.326 |
| YTA recall | 0.516 | 0.564 |

**Final-run config:** roberta-base full fine-tune, 60,000-post train subset, 3 epochs,
batch 16, lr 2e-5, **max length 512**, class weights NTA/YTA = **0.670 / 2.954**
(inverse-frequency 1.969 × a 1.5 YTA boost). Trained on a Tesla T4 (fp16).

**Interpretation.** The 512-token window plus the heavier YTA weighting did **not**
improve the balanced metric. The boost did what it was designed to do — pushed YTA
**recall up** (0.516 → 0.564, catches more YTA) — but at the cost of **precision**
(0.360 → 0.326, more false YTA calls), so YTA-F1 stayed flat and accuracy/macro-F1
slipped slightly. Takeaway: aggressive minority-class weighting just slides you along
the precision/recall curve; it doesn't beat the imbalance. By macro-F1 the **256
prototype remains the stronger model**, so it's the one used for the demo.

(Prototype on the **test** set — accuracy 0.735, macro-F1 0.622, YTA-F1 0.416 — plus
the baselines, 50/50-rebalanced numbers, and hand cases are in `PROTOTYPE_RESULTS.md`
and `out/eval_report.json`.)

## Explanation generator (stage 6, BART)

`facebook/bart-base`, sequence-to-sequence, fine-tuned to write the argument for a
given verdict, using agreeing top comments as targets.

- **Config:** 40,000 training pairs, 2,000 eval, 3 epochs, batch 8, lr 3e-5,
  max source 512, max target 200, min comment score 1.
- **Validation loss:** 2.94 (seq2seq cross-entropy; generation has no accuracy metric).
- **Quality (honest):** fluent and on-topic, but **shallow** — on harder posts it gets
  generic or circular. That's expected for a small model trained on short Reddit
  comments: it learned the surface form of an AITA comment, not deep reasoning.
  Demonstrated live in the web UI. **Future work:** a larger or instruction-tuned
  generator, and richer/longer training targets.

## Integration (stage 7, web app)

`model/serve.py` — a single-file Flask app. Paste a post → the RoBERTa classifier
predicts the verdict + confidence → the BART model writes the explanation → both
render in the browser, with the "how the community would vote, not a moral judgement"
disclaimer. Runs on CPU (no GPU needed). The default classifier is `out/model_512`
(the retrain); pass `--classifier out/model` to use the 256 prototype.

## Where the artifacts live

| Artifact | Location | In git? |
|---|---|---|
| Baseline + eval reports | `out/baseline_report.json`, `out/eval_report.json` | yes |
| Dataset stats | `out/stats.json` | yes |
| Classifier (256 prototype, ~499 MB) | `out/model/` | no (too big) |
| Classifier (512 retrain, ~499 MB) | `out/model_512/` | no (too big) |
| Explanation generator (~558 MB) | `out/explainer/` | no (too big) |
| Full dataset (757 MB) | external storage | no |

The model weights are gitignored (over GitHub's 100 MB limit), but every **number**
needed for the report is in this file, `PROTOTYPE_RESULTS.md`, and the tracked JSON
reports.
