"""
Local web UI for the AITA system (roadmap stage 7).

Wraps the classifier -> generator hand-off from explain.py in a small Flask app.
You paste a post, it predicts the verdict (NTA / YTA) and writes the argument
for that verdict, exactly like `python model/explain.py` but in the browser.

Both models are loaded ONCE at startup (they are ~500 MB each to load, so we do
not want to reload per request). Then every request is just a forward pass.

    python model/serve.py                 # http://127.0.0.1:5000
    python model/serve.py --port 8000     # pick another port
    python model/serve.py --host 0.0.0.0  # expose on your network (see README)

See README.md ("Running the web UI") for setup. The models must already be in
out/model_512/ (or pass --classifier) and out/explainer/ -- see cluster/README.md
for how to train them.
"""
from __future__ import annotations

import argparse
import os

import torch
from flask import Flask, jsonify, request
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          AutoModelForSeq2SeqLM)

from common import MODEL_DIR, EXPLAINER_DIR, OUT_DIR, ID2LABEL, format_explainer_input
from explain import DISCLAIMER, _device, classify, explain

app = Flask(__name__)

# Filled in by load_models() before the server starts serving.
CTOK = CMODEL = ETOK = EMODEL = None


def load_models(classifier_dir: str, explainer_dir: str) -> None:
    """Load both models into module globals. Called once at startup."""
    global CTOK, CMODEL, ETOK, EMODEL
    for name, path in (("classifier", classifier_dir), ("explainer", explainer_dir)):
        if not os.path.isdir(path):
            raise SystemExit(
                f"{name} not found at {path}\n"
                "Train it first (see cluster/README.md) or pass --classifier / "
                "--explainer with the right path."
            )
    print(f"loading classifier from {classifier_dir} ...", flush=True)
    CTOK = AutoTokenizer.from_pretrained(classifier_dir)
    CMODEL = _device(AutoModelForSequenceClassification.from_pretrained(classifier_dir))
    print(f"loading explainer from {explainer_dir} ...", flush=True)
    ETOK = AutoTokenizer.from_pretrained(explainer_dir)
    EMODEL = _device(AutoModelForSeq2SeqLM.from_pretrained(explainer_dir))
    dev = "GPU" if torch.cuda.is_available() else "CPU"
    print(f"models ready (running on {dev}).", flush=True)


@app.get("/")
def index():
    return PAGE


@app.post("/api/explain")
def api_explain():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    forced = data.get("verdict") or None          # "NTA" / "YTA" / None
    if not text:
        return jsonify(error="Please paste a post first."), 400
    if forced not in (None, "NTA", "YTA"):
        return jsonify(error="verdict must be NTA, YTA, or empty."), 400

    probs = None
    if forced:
        verdict = forced
    else:
        verdict, probs = classify(CTOK, CMODEL, text)
    explanation = explain(ETOK, EMODEL, verdict, text)

    return jsonify(
        verdict=verdict,
        meaning=("you are NOT the asshole" if verdict == "NTA"
                 else "YOU are the asshole"),
        probs=probs,                               # None when the verdict was forced
        explanation=explanation,
        forced=bool(forced),
        disclaimer=DISCLAIMER,
    )


# --- the page (one self-contained file: HTML + CSS + JS, no build step) ------
# Direction C: a Reddit-style forum post card. Reddit-ORANGE accent and the
# subreddit name are used for ATTRIBUTION only -- no Reddit/Snoo trademark logo,
# and the header says this is not affiliated with Reddit. Squared corners
# throughout (no pill shapes) per the "less bubbly" brief.
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AITA verdict + explanation</title>
<style>
  :root {
    color-scheme: light dark;
    --bg: #f6f7f8; --card: #ffffff; --ink: #1b1b1d; --muted: #7c7f81;
    --line: #e2e3e5; --rail: #f8f9fa; --field: #ffffff;
    --orange: #ff4500; --orange-ink: #d93a00;
    --green: #2f8f4e; --red: #d93a2b;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0b0b0c; --card: #161617; --ink: #d7dadc; --muted: #818384;
      --line: #2a2b2d; --rail: #1d1d1f; --field: #1d1d1f;
      --green: #4ec98a; --red: #e86a5c;
    }
  }
  * { box-sizing: border-box; }
  body {
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    max-width: 720px; margin: 0 auto; padding: 1.75rem 1.1rem 4rem;
    line-height: 1.5; color: var(--ink); background: var(--bg);
  }
  .site { display: flex; align-items: center; gap: 10px; margin-bottom: .4rem; }
  .site .mark {
    width: 30px; height: 30px; border-radius: 50%; background: var(--orange);
    color: #fff; font-weight: 700; font-size: 15px; display: flex;
    align-items: center; justify-content: center; flex: none;
  }
  .site .name { font-weight: 700; font-size: 1.05rem; }
  .site .src { margin-left: auto; font-size: 11.5px; color: var(--muted); text-align: right; max-width: 42%; }
  .intro { color: var(--muted); font-size: .92rem; margin: 0 0 1.1rem; }

  .composer { border: 1px solid var(--line); background: var(--card); padding: 12px; border-radius: 4px; }
  textarea {
    width: 100%; min-height: 150px; padding: .7rem; font: inherit;
    border: 1px solid var(--line); border-radius: 3px; resize: vertical;
    background: var(--field); color: var(--ink);
  }
  textarea:focus { outline: 2px solid var(--orange); outline-offset: -1px; border-color: var(--orange); }
  .row { display: flex; align-items: center; gap: 1rem; margin-top: 10px; flex-wrap: wrap; }
  button {
    font: inherit; font-weight: 700; padding: .55rem 1.5rem; border: 0;
    border-radius: 3px; background: var(--orange); color: #fff; cursor: pointer;
    letter-spacing: .01em;
  }
  button:hover { background: var(--orange-ink); }
  button:disabled { opacity: .55; cursor: default; }
  label.force { font-size: .88rem; color: var(--muted); display: flex; align-items: center; gap: .4rem; }
  select { font: inherit; padding: .35rem .5rem; border-radius: 3px; background: var(--field); color: var(--ink); border: 1px solid var(--line); }

  .post { display: flex; margin-top: 1.25rem; border: 1px solid var(--line); background: var(--card); border-radius: 4px; overflow: hidden; }
  .rail { width: 60px; flex: none; background: var(--rail); border-right: 1px solid var(--line);
          display: flex; flex-direction: column; align-items: center; justify-content: center;
          gap: 4px; padding: 14px 0; color: var(--muted); }
  .rail .arrow { font-size: 16px; line-height: 1; }
  .rail .pct { font-weight: 700; font-size: 15px; }
  .rail .pct.NTA { color: var(--green); }
  .rail .pct.YTA { color: var(--red); }
  .main { padding: 16px 20px; flex: 1; min-width: 0; }
  .ptext { font-size: 14.5px; line-height: 1.55; color: var(--ink); margin: 0 0 16px; white-space: pre-wrap; }
  .vrow { display: flex; align-items: center; gap: 10px; margin-bottom: 2px; }
  .chip { font-weight: 700; font-size: 13px; color: #fff; padding: 3px 11px; border-radius: 3px; }
  .chip.NTA { background: var(--green); }
  .chip.YTA { background: var(--red); }
  .meaning { color: var(--muted); font-size: 13px; }
  .splits { display: flex; gap: 14px; margin: 14px 0; font-size: 12px; color: var(--muted); }
  .splits .s { flex: 1; }
  .splits .t { height: 6px; background: var(--line); margin-top: 4px; border-radius: 2px; overflow: hidden; }
  .splits .t i { display: block; height: 100%; }
  .splits .t.NTA i { background: var(--green); }
  .splits .t.YTA i { background: var(--red); }
  .forced-note { font-size: 12px; color: var(--muted); margin: 0 0 12px; }
  .expl { font-size: 14.5px; line-height: 1.6; background: var(--rail); border: 1px solid var(--line);
          padding: 13px 15px; border-radius: 3px; white-space: pre-wrap; }
  .disc { margin: 14px 0 0; font-size: 12px; color: var(--muted); }
  .err { color: var(--red); margin-top: 1.25rem; font-size: .95rem; }
</style>
</head>
<body>
  <header class="site">
    <span class="mark" aria-hidden="true">r/</span>
    <span class="name">r/AmItheAsshole</span>
    <span class="src">verdict predictor &middot; data from r/AmItheAsshole, not affiliated with Reddit</span>
  </header>
  <p class="intro">Paste a post. The classifier predicts the verdict; the generator writes the argument for it.</p>

  <div class="composer">
    <textarea id="text" placeholder="AITA for eating my roommate's leftovers that had been in the fridge for a week?"></textarea>
    <div class="row">
      <button id="go">Get verdict</button>
      <label class="force">
        Force a side:
        <select id="verdict">
          <option value="">use the classifier</option>
          <option value="NTA">NTA</option>
          <option value="YTA">YTA</option>
        </select>
      </label>
    </div>
  </div>

  <div id="out"></div>

<script>
const $ = (id) => document.getElementById(id);
const go = $("go"), out = $("out");
const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

function split(name, p) {
  const pct = (p * 100).toFixed(1);
  return `<div class="s">${name} ${pct}%<div class="t ${name}"><i style="width:${pct}%"></i></div></div>`;
}

async function run() {
  const text = $("text").value.trim();
  if (!text) { out.innerHTML = '<p class="err">Please paste a post first.</p>'; return; }
  go.disabled = true; go.textContent = "Thinking...";
  out.innerHTML = "";
  try {
    const res = await fetch("/api/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, verdict: $("verdict").value || null }),
    });
    const d = await res.json();
    if (!res.ok) { out.innerHTML = `<p class="err">${d.error || "Something went wrong."}</p>`; return; }

    const win = d.probs ? Math.max(d.probs.NTA, d.probs.YTA) : null;
    const rail = win !== null
      ? `<span class="arrow">&#9650;</span><span class="pct ${d.verdict}">${Math.round(win * 100)}%</span><span class="arrow">&#9660;</span>`
      : `<span class="arrow">&#9650;</span><span class="pct">&mdash;</span><span class="arrow">&#9660;</span>`;
    const splits = d.probs
      ? `<div class="splits">${split("NTA", d.probs.NTA)}${split("YTA", d.probs.YTA)}</div>`
      : "";
    const note = d.forced ? `<p class="forced-note">Verdict forced to ${d.verdict}; the classifier was skipped.</p>` : "";

    out.innerHTML =
      `<article class="post">`
      + `<aside class="rail">${rail}</aside>`
      + `<div class="main">`
      + `<p class="ptext">${esc(text)}</p>`
      + `<div class="vrow"><span class="chip ${d.verdict}">${d.verdict}</span>`
      + `<span class="meaning">${d.meaning}</span></div>`
      + note + splits
      + `<div class="expl">${esc(d.explanation)}</div>`
      + `<p class="disc">${d.disclaimer}</p>`
      + `</div></article>`;
  } catch (e) {
    out.innerHTML = `<p class="err">Request failed: ${e}</p>`;
  } finally {
    go.disabled = false; go.textContent = "Get verdict";
  }
}

go.addEventListener("click", run);
$("text").addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") run();
});
</script>
</body>
</html>"""


def main():
    ap = argparse.ArgumentParser(description="Local web UI for the AITA system.")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (default 127.0.0.1 = this machine only)")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--classifier", default=os.path.join(OUT_DIR, "model_512"),
                    help="verdict classifier dir (default: out/model_512, the "
                         "512-token retrain; use out/model for the 256 prototype)")
    ap.add_argument("--explainer", default=EXPLAINER_DIR)
    args = ap.parse_args()

    load_models(args.classifier, args.explainer)
    print(f"\nserving on http://{args.host}:{args.port}  (Ctrl+C to stop)\n", flush=True)
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
