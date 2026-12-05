"""
Fine-tune facebook/bart-base to WRITE the explanation behind an AITA verdict.

This is roadmap stage 6, the generator half of the system. The classifier says
NTA or YTA; this model writes the short argument a redditor would give for that
call. It is trained on the agreeing top comments we pulled out during
preprocessing (explanations.jsonl), with each post's title and body as the input
and the top comment as the target. The verdict is prepended to the input so the
generator argues for a specific call -- at integration time we hand it whatever
the classifier predicted.

The saved model, tokenizer, and metrics land in out/explainer/, so inference
(model/explain.py) never has to retrain.

Quick smoke test (tiny, just checks the wiring):
    python model/train_explainer.py --max-train 200 --max-eval 40 --epochs 1

Real run:
    python model/train_explainer.py --max-train 40000 --max-eval 2000 --epochs 3
"""
from __future__ import annotations

import argparse, json, os
import torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM,
                          Seq2SeqTrainingArguments, Seq2SeqTrainer,
                          DataCollatorForSeq2Seq)

from common import (DEFAULT_DATA, DEFAULT_EXPLANATIONS, EXPLAINER_DIR, OUT_DIR,
                    BASE_EXPLAINER, load_explanations)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA, help="posts.jsonl (for the post text)")
    ap.add_argument("--explanations", default=DEFAULT_EXPLANATIONS, help="explanations.jsonl (targets)")
    ap.add_argument("--base-model", default=BASE_EXPLAINER)
    ap.add_argument("--max-train", type=int, default=40000)
    ap.add_argument("--max-eval", type=int, default=2000)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-src-len", type=int, default=512)   # post is the long side
    ap.add_argument("--max-tgt-len", type=int, default=200)   # explanations are short
    ap.add_argument("--min-score", type=int, default=1, help="skip targets scored below this")
    ap.add_argument("--out", default=EXPLAINER_DIR)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f"cuda: {torch.cuda.is_available()}  device: "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    print("loading + joining data (this streams the big posts file once)...")
    tr_in, tr_tg, _ = load_explanations(args.explanations, args.data, "train",
                                        args.max_train, min_score=args.min_score)
    va_in, va_tg, _ = load_explanations(args.explanations, args.data, "val",
                                        args.max_eval, min_score=args.min_score)
    print(f"  train pairs={len(tr_in)}  val pairs={len(va_in)}")
    if not tr_in:
        raise SystemExit("No training pairs built -- check the --data / --explanations paths.")

    tok = AutoTokenizer.from_pretrained(args.base_model)

    def tokenize(batch):
        enc = tok(batch["src"], truncation=True, max_length=args.max_src_len)
        lab = tok(text_target=batch["tgt"], truncation=True, max_length=args.max_tgt_len)
        enc["labels"] = lab["input_ids"]
        return enc

    dtr = Dataset.from_dict({"src": tr_in, "tgt": tr_tg}).map(
        tokenize, batched=True, remove_columns=["src", "tgt"])
    dva = Dataset.from_dict({"src": va_in, "tgt": va_tg}).map(
        tokenize, batched=True, remove_columns=["src", "tgt"])

    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)

    # bf16 needs Ampere+ (e.g. an RTX 4070); a Tesla T4 is Turing and only does
    # fp16. Pick whichever the GPU actually supports so this runs on both.
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = use_cuda and not use_bf16
    print(f"mixed precision: {'bf16' if use_bf16 else 'fp16' if use_fp16 else 'off'}")
    targs = Seq2SeqTrainingArguments(
        output_dir=os.path.join(OUT_DIR, "explainer_tmp"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=200,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        bf16=use_bf16,
        fp16=use_fp16,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model, args=targs, train_dataset=dtr, eval_dataset=dva,
        processing_class=tok,
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
    )
    trainer.train()
    metrics = trainer.evaluate()
    print("val metrics:", json.dumps({k: round(float(v), 4) for k, v in metrics.items()
                                      if isinstance(v, (int, float))}, indent=2))

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_val_metrics.json"), "w") as f:
        json.dump({"args": vars(args),
                   "val_metrics": {k: float(v) for k, v in metrics.items()
                                   if isinstance(v, (int, float))}}, f, indent=2)
    print("saved explainer ->", args.out)

    # Read a couple of generations so you can eyeball quality without a second step.
    print("\n--- sample generations on val ---")
    model.eval()
    for src in va_in[:3]:
        enc = tok(src, truncation=True, max_length=args.max_src_len, return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=args.max_tgt_len, num_beams=4,
                             no_repeat_ngram_size=3, early_stopping=True)
        gen = tok.decode(out[0], skip_special_tokens=True)
        print("\nINPUT :", src[:200].replace("\n", " "), "...")
        print("OUTPUT:", gen)


if __name__ == "__main__":
    main()
