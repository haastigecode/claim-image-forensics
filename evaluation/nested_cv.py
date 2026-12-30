"""Nested cross-validation on stored benchmark scores, at a 5% false positive rate.

    python -m evaluation.nested_cv results/benchmark-.../predictions.csv
                                   [--out DIR] [--outer 5] [--inner 4] [--repeats 5] [--seed 0]

The models are frozen, so only what is chosen from data needs cross-validation:
which score to use (PROBE's five aggregations, DinoLizer, or a fusion of both)
and the decision threshold. Per outer fold:

  inner loop   on the outer training part only: every candidate is fitted on
               inner-train, thresholded at 5% FPR on inner-train reals, and its
               recall measured on inner-test. The candidate with the highest mean
               inner recall (ties: AUC) is selected.
  outer test   the selected candidate is refitted on the whole outer training
               part, thresholded at 5% FPR on its reals, and measured once on the
               outer test part: AUC, recall, and the actual FPR.

Folds are stratified by label and grouped by generator (every AI generator in one
fold, so the test is on unseen generators); random stratified folds are run too,
for comparison. The outer CV is repeated with different seeds. The upstream
threshold 0.5 needs no fitting and is reported on all images as the baseline.

A monotone calibration does not change which images pass a 5%-FPR threshold, so
calibration is not a separate choice here; the fusion (logistic regression on the
logits) is calibrated by construction.

Writes in --out (default: next to predictions.csv, nested-cv/; gitignored):
  index.html     summary, confusion matrices, what the inner loop selected
  folds.csv      one row per repeat, fold type, outer fold and pipeline
  oof.csv        out-of-fold decisions of the selected pipeline (first repeat)
  summary.json   the numbers in index.html
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import benchmark as bm
from evaluation import data_report as dr

OPERATING_FPR = dr.OPERATING_FPR
UPSTREAM_THRESHOLD = 0.5
DEFAULT_SCORES = {"probe": "probe_mean", "dinolizer": "dinolizer"}     # what each model reports by default


# --- data -----------------------------------------------------------------------

def wide(pred: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """One row per image with every score as a column; images missing a score are dropped (count returned)."""
    ok = pred[pred["error"] == ""]
    parts = []
    probe = ok[ok["model"] == "probe"]
    if not probe.empty:
        cols = {f"score_{a}": f"probe_{a}" for a in bm.PROBE_AGGREGATIONS if probe[f"score_{a}"].notna().any()}
        parts.append(probe.set_index("file")[list(cols)].rename(columns=cols))
    dino = ok[ok["model"] == "dinolizer"]
    if not dino.empty:
        parts.append(dino.set_index("file")[["score"]].rename(columns={"score": "dinolizer"}))
    if not parts:
        raise ValueError("no PROBE or DinoLizer scores in the predictions")
    info = pred.drop_duplicates("file").set_index("file")[["label", "generator"]]
    df = info.join(pd.concat(parts, axis=1), how="inner")
    n_all = pred["file"].nunique()
    df = df.dropna()
    return df.reset_index(), n_all - len(df)


def logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


# --- candidates -------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    name: str
    columns: tuple[str, ...]

    @property
    def fusion(self) -> bool:
        return len(self.columns) > 1

    def fit(self, train: pd.DataFrame):
        """Return a scoring function fitted on `train` (only the fusion learns anything)."""
        if not self.fusion:
            col = self.columns[0]
            return lambda d: d[col].to_numpy(dtype=float)
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        cols = list(self.columns)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        model.fit(logit(train[cols].to_numpy()), train["label"].to_numpy())
        return lambda d: model.decision_function(logit(d[cols].to_numpy()))


def candidates(df: pd.DataFrame) -> list[Candidate]:
    scores = [c for c in df.columns if c.startswith("probe_") or c == "dinolizer"]
    out = [Candidate(c, (c,)) for c in scores]
    if "probe_mean" in scores and "dinolizer" in scores:
        out.append(Candidate("fusion: probe_mean + dinolizer", ("probe_mean", "dinolizer")))
    if len(scores) > 2:
        out.append(Candidate("fusion: all scores", tuple(scores)))
    return out


# --- folds and evaluation -----------------------------------------------------------

def splits(df: pd.DataFrame, k: int, seed: int, grouped: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified (and optionally generator-grouped) folds; folds without both labels are left out."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    y = df["label"].to_numpy()
    k = min(k, int(np.bincount(y, minlength=2).min()))
    if grouped:
        k = min(k, df.loc[df["label"] == 1, "generator"].nunique())
    if k < 2:
        return []
    if grouped:
        it = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(df, y, dr.fold_groups(df))
    else:
        it = StratifiedKFold(k, shuffle=True, random_state=seed).split(df, y)
    return [(tr, te) for tr, te in it if len(np.unique(y[tr])) == 2 and len(np.unique(y[te])) == 2]


def evaluate(cand: Candidate, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit on train, threshold at 5% FPR on train reals, measure on test."""
    from sklearn.metrics import roc_auc_score
    score = cand.fit(train)
    y_tr, y_te = train["label"].to_numpy(), test["label"].to_numpy()
    cut = dr.threshold_at_fpr(score(train)[y_tr == 0], OPERATING_FPR)
    s = score(test)
    decision = s > cut
    return {"auc": float(roc_auc_score(y_te, s)), "threshold": float(cut), "decision": decision,
            **dr.confusion(y_te, decision)}


def select(cands: list[Candidate], train: pd.DataFrame, k: int, seed: int, grouped: bool) -> tuple[Candidate, dict]:
    """Inner loop: the candidate with the highest mean inner recall at 5% FPR (ties: mean inner AUC)."""
    inner = splits(train, k, seed, grouped)
    if not inner:
        raise ValueError("too few images for the inner folds")
    means = {}
    for c in cands:
        res = [evaluate(c, train.iloc[tr], train.iloc[te]) for tr, te in inner]
        recall = np.mean([r["tp"] / max(1, r["tp"] + r["fn"]) for r in res])
        means[c.name] = (float(recall), float(np.mean([r["auc"] for r in res])))
    best = max(cands, key=lambda c: means[c.name])
    return best, means


def nested_cv(df: pd.DataFrame, outer: int = 5, inner: int = 4, repeats: int = 5, seed: int = 0,
              grouped: bool = True, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows per (repeat, outer fold, pipeline): the selected pipeline and every fixed candidate.

    Returns (folds, oof): oof holds the selected pipeline's out-of-fold decisions of the first repeat."""
    cands = candidates(df)
    rows, oof = [], []
    kind = "grouped" if grouped else "random"
    for r in range(repeats):
        outer_splits = splits(df, outer, seed + r, grouped)
        if not outer_splits:
            raise ValueError(f"too few images for {outer} {kind} outer folds")
        for f, (tr, te) in enumerate(outer_splits):
            train, test = df.iloc[tr], df.iloc[te]
            chosen, inner_means = select(cands, train, inner, seed + 1000 * (r + 1) + f, grouped)
            for name, cand in [("selected (nested)", chosen)] + [(c.name, c) for c in cands]:
                res = evaluate(cand, train, test)
                decision = res.pop("decision")
                rows.append({"folds": kind, "repeat": r, "fold": f, "pipeline": name, "chosen": cand.name,
                             "n_test": len(test), "n_test_real": int((test["label"] == 0).sum()), **res,
                             "inner_recall": inner_means[cand.name][0]})
                if r == 0 and name == "selected (nested)":
                    oof.append(test[["file", "label", "generator"]].assign(fold=f, chosen=cand.name,
                                                                            called_ai=decision.astype(int)))
        log(f"  {kind} repeat {r + 1}/{repeats}: selected "
            + ", ".join(sorted({x['chosen'] for x in rows if x['repeat'] == r and x['folds'] == kind
                                and x['pipeline'] == 'selected (nested)'})))
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre, half = (p + z * z / (2 * n)), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    """Per fold type and pipeline: mean ± sd AUC over outer folds; recall and FPR pooled per repeat, then
    mean ± sd over repeats; the confusion matrix and Wilson intervals of the first repeat."""
    out = []
    for (kind, name), g in folds.groupby(["folds", "pipeline"], sort=False):
        per_rep = g.groupby("repeat")[["tp", "fp", "tn", "fn"]].sum()
        recall = per_rep["tp"] / (per_rep["tp"] + per_rep["fn"])
        fpr = per_rep["fp"] / (per_rep["fp"] + per_rep["tn"])
        first = per_rep.iloc[0]
        out.append({"folds": kind, "pipeline": name, "auc_mean": g["auc"].mean(), "auc_sd": g["auc"].std(ddof=1),
                    "recall_mean": recall.mean(), "recall_sd": recall.std(ddof=1) if len(recall) > 1 else 0.0,
                    "fpr_mean": fpr.mean(), "fpr_sd": fpr.std(ddof=1) if len(fpr) > 1 else 0.0,
                    "recall_ci": wilson(int(first["tp"]), int(first["tp"] + first["fn"])),
                    "fpr_ci": wilson(int(first["fp"]), int(first["fp"] + first["tn"])),
                    "confusion": {k: int(first[k]) for k in ("tn", "fp", "fn", "tp")},
                    "n_folds": len(g)})
    return pd.DataFrame(out)


def upstream_baseline(df: pd.DataFrame) -> list[dict]:
    """The upstream threshold 0.5 on each model's default score: nothing is fitted, so all images count."""
    y = df["label"].to_numpy()
    out = []
    for model, col in DEFAULT_SCORES.items():
        if col not in df:
            continue
        c = dr.confusion(y, df[col].to_numpy() >= UPSTREAM_THRESHOLD)
        out.append({"model": model, "score": col, "confusion": c,
                    "recall": c["tp"] / max(1, c["tp"] + c["fn"]), "recall_ci": wilson(c["tp"], c["tp"] + c["fn"]),
                    "fpr": c["fp"] / max(1, c["fp"] + c["tn"]), "fpr_ci": wilson(c["fp"], c["fp"] + c["tn"])})
    return out


# --- HTML -----------------------------------------------------------------------

def _pm(mean: float, sd: float, pct: bool) -> str:
    if pct:
        return f"{dr.fmt_pct(mean)} ± {100 * sd:.1f}"
    return f"{mean:.3f} ± {sd:.3f}"


def _ci(ci: tuple[float, float]) -> str:
    return f"{dr.fmt_pct(ci[0])}–{dr.fmt_pct(ci[1])}"


def render(summary: pd.DataFrame, folds: pd.DataFrame, baseline: list[dict], meta: dict) -> str:
    esc = dr.esc
    parts = [f"<h1>Nested cross-validation at {OPERATING_FPR:.0%} FPR</h1>",
             f'<p class="muted">{esc(meta["predictions"])} · {meta["n_images"]} images ({meta["n_real"]} real, '
             f'{meta["n_ai"]} AI, {meta["n_generators"]} AI generators) · {meta["outer"]} outer × {meta["inner"]} '
             f'inner folds × {meta["repeats"]} repeats · generated {meta["generated"]}</p>']
    if meta["n_dropped"]:
        parts.append(f'<p class="warn">{meta["n_dropped"]} images without every score are left out.</p>')
    parts.append('<div class="warn"><b>Local only.</b> File names come from non-commercial benchmarks '
                 '(CC BY-NC / BY-NC-SA): keep this page on this machine.</div>')

    sel = summary[summary["pipeline"] == "selected (nested)"].set_index("folds")
    parts.append("<h2>Answer</h2><p>The honest estimate is the <b>selected (nested)</b> pipeline: the score and "
                 "threshold were chosen without ever seeing the test images. <b>Grouped</b> folds test on AI "
                 "generators the selection never saw; <b>random</b> folds mix generators and are optimistic.</p>")
    rows = []
    for kind in ("grouped", "random"):
        if kind not in sel.index:
            continue
        s = sel.loc[kind]
        rows.append({"folds": kind, "AUC": _pm(s["auc_mean"], s["auc_sd"], False),
                     "recall at 5% FPR": _pm(s["recall_mean"], s["recall_sd"], True),
                     "recall 95% interval": _ci(s["recall_ci"]),
                     "actual FPR": _pm(s["fpr_mean"], s["fpr_sd"], True), "FPR 95% interval": _ci(s["fpr_ci"])})
    parts.append(dr.table(pd.DataFrame(rows)))
    parts.append('<p class="muted">AUC: mean ± sd over all outer folds. Recall and FPR: pooled over the outer '
                 'folds of one repeat, mean ± sd (in points) over repeats. The 95% intervals (Wilson) and the '
                 'confusion matrices are from the first repeat, where every image is tested exactly once. '
                 'The threshold targets 5% FPR on training reals; the actual FPR on unseen reals is what '
                 'a customer would see.</p>')
    parts.append('<div class="charts">')
    for kind in ("grouped", "random"):
        if kind in sel.index:
            parts.append(dr.confusion_html(sel.loc[kind]["confusion"], f"Selected (nested), {kind} folds"))
    for b in baseline:
        parts.append(dr.confusion_html(b["confusion"], f"{esc(b['model'])} at upstream 0.5 (all images)"))
    parts.append("</div>")

    parts.append("<h2>Upstream baseline: threshold 0.5</h2><p>No fitting, so every image is a test image.</p>")
    parts.append(dr.table(pd.DataFrame([{"model": b["model"], "score": b["score"], "recall": dr.fmt_pct(b["recall"]),
                                         "recall 95% interval": _ci(b["recall_ci"]), "FPR": dr.fmt_pct(b["fpr"]),
                                         "FPR 95% interval": _ci(b["fpr_ci"])} for b in baseline])))

    chosen = (folds[folds["pipeline"] == "selected (nested)"].groupby(["folds", "chosen"]).size()
              .reset_index(name="outer folds").sort_values(["folds", "outer folds"], ascending=[True, False]))
    parts.append("<h2>What the inner loop selected</h2><p>How often each candidate won the inner loop. A stable "
                 "choice means the selection is not noise.</p>" + dr.table(chosen))

    parts.append("<h2>Every candidate, fixed</h2><p>Each candidate on its own, with only its threshold fitted per "
                 "outer fold. Picking the best row here <i>after</i> seeing it is the optimism the nested loop "
                 "avoids; use it to see how much the choice matters.</p>")
    fixed = []
    for _, s in summary.iterrows():
        fixed.append({"folds": s["folds"], "pipeline": s["pipeline"], "AUC": _pm(s["auc_mean"], s["auc_sd"], False),
                      "recall at 5% FPR": _pm(s["recall_mean"], s["recall_sd"], True),
                      "actual FPR": _pm(s["fpr_mean"], s["fpr_sd"], True)})
    parts.append(dr.table(pd.DataFrame(fixed)))

    parts.append("<h2>Caveats</h2><ul>"
                 "<li><b>Small test folds.</b> With about 20 real images per outer fold, one false alarm is 5 points "
                 "of FPR. Read the intervals, not the second decimal.</li>"
                 "<li><b>Shortcut.</b> The data report shows that file facts alone (format, size) separate real "
                 "from AI on this benchmark. A high recall here is not yet evidence that a model detects AI rather "
                 "than format or size.</li>"
                 "<li><b>No car damage.</b> This is a general benchmark; the car-damage set is the target-domain "
                 "test and is never used for selection.</li>"
                 "<li><b>Few generators.</b> Small generators share a fold with others; grouped CV estimates the "
                 "loss on unseen generators, but only for generators like these.</li></ul>")
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>Nested cross-validation</title>'
            f'<style>{dr.CSS}</style></head><body><main class="viz-root">{"".join(parts)}</main></body></html>')


# --- CLI ------------------------------------------------------------------------

def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if math.isnan(x) else float(x)
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    return x


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path, help="predictions.csv of an evaluation.benchmark run")
    parser.add_argument("--out", type=Path, help="output folder (default: <predictions folder>/nested-cv)")
    parser.add_argument("--outer", type=int, default=5, help="outer folds (default 5)")
    parser.add_argument("--inner", type=int, default=4, help="inner folds (default 4)")
    parser.add_argument("--repeats", type=int, default=5, help="repeats of the outer CV with new seeds (default 5)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.predictions.exists():
        print(f"not found: {args.predictions}", file=sys.stderr)
        return 1
    try:
        df, n_dropped = wide(bm.load_predictions(args.predictions))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    out = args.out or args.predictions.parent / "nested-cv"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(df)} images, candidates: {', '.join(c.name for c in candidates(df))}")
    try:
        results = [nested_cv(df, args.outer, args.inner, args.repeats, args.seed, grouped=g) for g in (True, False)]
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    folds = pd.concat([f for f, _ in results], ignore_index=True)
    oof = pd.concat([o.assign(folds=k) for (_, o), k in zip(results, ("grouped", "random"))], ignore_index=True)
    summary, baseline = summarise(folds), upstream_baseline(df)
    meta = {"predictions": str(args.predictions), "n_images": len(df), "n_dropped": n_dropped,
            "n_real": int((df["label"] == 0).sum()), "n_ai": int((df["label"] == 1).sum()),
            "n_generators": int(df.loc[df["label"] == 1, "generator"].nunique()),
            "outer": args.outer, "inner": args.inner, "repeats": args.repeats, "seed": args.seed,
            "operating_fpr": OPERATING_FPR, "generated": f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC"}
    folds.to_csv(out / "folds.csv", index=False)
    oof.to_csv(out / "oof.csv", index=False)
    (out / "summary.json").write_text(json.dumps(_jsonable(
        {"meta": meta, "summary": summary.to_dict("records"), "upstream_baseline": baseline}), indent=2))
    (out / "index.html").write_text(render(summary, folds, baseline, meta), encoding="utf-8")
    for _, s in summary[summary["pipeline"] == "selected (nested)"].iterrows():
        print(f"  {s['folds']:7s} selected (nested): AUC {s['auc_mean']:.3f} ± {s['auc_sd']:.3f}, recall at 5% FPR "
              f"{dr.fmt_pct(s['recall_mean'])} ± {100 * s['recall_sd']:.1f}, actual FPR {dr.fmt_pct(s['fpr_mean'])}")
    print(f"written: {out / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
