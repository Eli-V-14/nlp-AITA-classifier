"""
Verdict + explanation for a new post: the two models working together.

This loads the classifier (out/model/) and the explanation generator
(out/explainer/), predicts the verdict, then writes the argument for that
verdict. That classifier -> generator hand-off is the heart of roadmap stage 7;
all that is left after it is wrapping a web page around this.

    python model/explain.py --text "AITA for eating my roommate's leftovers?"
    python model/explain.py --file some_post.txt
    echo "WIBTA if I skipped the wedding?" | python model/explain.py

Pass --verdict NTA or --verdict YTA to force the explanation toward one side
instead of using the classifier (useful for seeing both arguments).
"""
from __future__ import annotations

import argparse, sys
import torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          AutoModelForSeq2SeqLM)

from common import MODEL_DIR, EXPLAINER_DIR, ID2LABEL, format_explainer_input

DISCLAIMER = ("Note: this reflects how the r/AmItheAsshole community would likely "
              "vote, not an objective or moral judgement of the situation.")


def _device(model):
    if torch.cuda.is_available():
        model.cuda()
    model.eval()
    return model


@torch.no_grad()
def classify(tok, model, text, max_len=256):
    enc = tok(text, truncation=True, max_length=max_len, return_tensors="pt").to(model.device)
    probs = torch.softmax(model(**enc).logits, dim=-1)[0].tolist()
    pred = int(max(range(len(probs)), key=lambda i: probs[i]))
    return ID2LABEL[pred], {ID2LABEL[i]: round(p, 4) for i, p in enumerate(probs)}


@torch.no_grad()
def explain(tok, model, verdict, text, max_src_len=512, max_tgt_len=200):
    src = format_explainer_input(verdict, "", text)
    enc = tok(src, truncation=True, max_length=max_src_len, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=max_tgt_len, num_beams=4,
                        no_repeat_ngram_size=3, early_stopping=True)
    return tok.decode(out[0], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--file")
    ap.add_argument("--verdict", choices=["NTA", "YTA"],
                    help="force the explanation toward this verdict instead of the classifier's")
    ap.add_argument("--classifier", default=MODEL_DIR)
    ap.add_argument("--explainer", default=EXPLAINER_DIR)
    args = ap.parse_args()

    if args.text:
        text = args.text
    elif args.file:
        text = open(args.file, encoding="utf-8").read()
    else:
        text = sys.stdin.read()
    text = text.strip()
    if not text:
        sys.exit("No input text provided.")

    # verdict: from the classifier, unless the user forced one
    probs = None
    if args.verdict:
        verdict = args.verdict
    else:
        ctok = AutoTokenizer.from_pretrained(args.classifier)
        cmodel = _device(AutoModelForSequenceClassification.from_pretrained(args.classifier))
        verdict, probs = classify(ctok, cmodel, text)

    etok = AutoTokenizer.from_pretrained(args.explainer)
    emodel = _device(AutoModelForSeq2SeqLM.from_pretrained(args.explainer))
    explanation = explain(etok, emodel, verdict, text)

    meaning = "you are NOT the asshole" if verdict == "NTA" else "YOU are the asshole"
    print(f"\nVerdict: {verdict}   ({meaning})")
    if probs is not None:
        print(f"Probabilities: {probs}")
    print(f"\nExplanation:\n{explanation}")
    print(f"\n{DISCLAIMER}")


if __name__ == "__main__":
    main()
