"""Local HTML report on a benchmark: what the images look like and how real and AI differ besides being real or AI.

    python -m evaluation.data_report [--core] [--reddit] [--cf] [--limit N --seed S]
                                     [--predictions results/benchmark-.../predictions.csv]
                                     [--out DIR] [--per-group 24] [--refresh]

Reads labels.csv and images/ (scripts/download_datasets.py). Writes, in --out
(default results/data-report-<UTC>/, gitignored):
  index.html    one self-contained page: contact sheets, metadata differences,
                near-duplicates, a metadata-only "shortcut" classifier, and with
                --predictions the most confident mistakes per score
  metadata.csv  one row per image: format, size, JPEG quality estimate, EXIF, hash

The benchmark licences are non-commercial (CC BY-NC / BY-NC-SA): the report
embeds thumbnails of the images and must stay on this machine.

--limit and --seed select the same stratified sample as evaluation.benchmark,
so a report and a scoring run can cover exactly the same images.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from evaluation import benchmark as bm

OPERATING_FPR = 0.05            # project operating point: 5% false positive rate
DUPLICATE_BITS = 4              # dHash Hamming distance (of 64) counted as a near-duplicate
THUMB_PX = 192
LABEL_NAMES = {0: "real", 1: "AI"}
METADATA_COLUMNS = ["benchmark", "file", "label", "generator", "format", "mode", "width", "height", "megapixels",
                    "aspect", "file_bytes", "bits_per_pixel", "jpeg_quality", "subsampling", "progressive", "exif",
                    "camera", "icc", "multiple_of_8", "multiple_of_64", "dhash", "error"]

# IJG standard luminance quantisation table (natural order), used to estimate JPEG quality.
_IJG_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                      14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                      49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99])
_SUBSAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}


# --- per-image metadata -------------------------------------------------------

def ijg_table(quality: int) -> np.ndarray:
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return np.clip(np.floor((_IJG_LUMA * scale + 50) / 100), 1, 255)


_IJG_SUMS = {q: ijg_table(q).sum() for q in range(1, 101)}


def jpeg_quality(image: Image.Image) -> int | None:
    """Estimated IJG quality (1-100) from the luminance table; None for non-JPEG.

    Compares table sums, so it is independent of the table's storage order. For
    encoders with their own tables (cameras, some phones) it is an approximation.
    """
    tables = getattr(image, "quantization", None)
    if not tables or 0 not in tables:
        return None
    total = float(np.sum(tables[0]))
    return min(_IJG_SUMS, key=lambda q: abs(_IJG_SUMS[q] - total))


def dhash(image: Image.Image) -> str:
    """64-bit difference hash: robust to rescaling and recompression, as 16 hex digits."""
    grey = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (grey[:, 1:] > grey[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def image_metadata(path: Path) -> dict:
    """Header facts and a perceptual hash of one image file; never raises."""
    row = {"file_bytes": path.stat().st_size if path.exists() else 0}
    try:
        with Image.open(path) as image:
            fmt = image.format
            exif = image.getexif()
            make, model = exif.get(0x010F, ""), exif.get(0x0110, "")
            width, height = image.size
            row.update({
                "format": fmt, "mode": image.mode, "width": width, "height": height,
                "megapixels": width * height / 1e6, "aspect": max(width, height) / max(1, min(width, height)),
                "bits_per_pixel": row["file_bytes"] * 8 / max(1, width * height),
                "jpeg_quality": jpeg_quality(image) if fmt == "JPEG" else None,
                "subsampling": _jpeg_subsampling(image) if fmt == "JPEG" else "",
                "progressive": bool(image.info.get("progressive") or image.info.get("progression")),
                "exif": len(exif) > 0, "camera": f"{make} {model}".strip(),
                "icc": bool(image.info.get("icc_profile")),
                "multiple_of_8": width % 8 == 0 and height % 8 == 0,
                "multiple_of_64": width % 64 == 0 and height % 64 == 0,
            })
            if fmt == "JPEG":
                image.draft("RGB", (64, 64))          # fast reduced decode for the hash
            image.seek(0)
            row["dhash"] = dhash(ImageOps.exif_transpose(image))
            row["error"] = ""
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop the report
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _jpeg_subsampling(image: Image.Image) -> str:
    from PIL import JpegImagePlugin

    return _SUBSAMPLING.get(JpegImagePlugin.get_sampling(image), "other")


CHECKPOINT_EVERY = 500


def _save_cache(rows: list[dict], cache: Path, keep: dict) -> None:
    """Write measured rows plus cached rows of files not in this run, atomically (a kill leaves the old file)."""
    done = {x["file"] for x in rows}
    df = pd.DataFrame(rows + [r for f, r in keep.items() if f not in done])
    tmp = cache.with_suffix(".csv.tmp")
    df.reindex(columns=METADATA_COLUMNS).to_csv(tmp, index=False)
    tmp.replace(cache)


def collect_metadata(items: list[bm.Item], root: Path, cache: Path | None = None, refresh: bool = False,
                     log=print, checkpoint_every: int = CHECKPOINT_EVERY) -> pd.DataFrame:
    """metadata.csv rows for items, reusing a cache for files already measured.

    The cache is saved every checkpoint_every newly measured images, so an
    interrupted run continues where it stopped when started again.
    """
    known = {}
    if cache is not None and cache.exists() and not refresh:
        old = pd.read_csv(cache, keep_default_na=False)
        known = {r["file"]: r for r in old.to_dict("records")}
        if known:
            log(f"  reusing {sum(i.file in known for i in items)} measured images from {cache}")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
    rows, measured = [], 0
    for n, item in enumerate(items, 1):
        if item.file in known:
            rows.append(known[item.file])
            continue
        meta = image_metadata(root / item.file)
        rows.append({"benchmark": item.benchmark, "file": item.file, "label": item.label,
                     "generator": item.generator, **meta})
        measured += 1
        if measured % checkpoint_every == 0:
            log(f"  metadata {n}/{len(items)}")
            if cache is not None:
                _save_cache(rows, cache, known)
    if cache is not None:
        _save_cache(rows, cache, {})
    return _typed(pd.DataFrame(rows).reindex(columns=METADATA_COLUMNS))


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("label", "width", "height"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("megapixels", "aspect", "file_bytes", "bits_per_pixel", "jpeg_quality"):
        df[col] = pd.to_numeric(df[col].replace("", np.nan), errors="coerce")
    for col in ("progressive", "exif", "icc", "multiple_of_8", "multiple_of_64"):
        df[col] = df[col].map(lambda v: str(v).lower() == "true")
    for col in ("format", "mode", "subsampling", "camera", "dhash", "error", "generator", "benchmark"):
        df[col] = df[col].fillna("").astype(str).replace("nan", "")
    return df


# --- near-duplicates ----------------------------------------------------------

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def near_duplicates(meta: pd.DataFrame, max_bits: int = DUPLICATE_BITS, chunk: int = 1000) -> pd.DataFrame:
    """Pairs of images whose dHash differs in at most max_bits of 64 bits (i < j)."""
    ok = meta[meta["dhash"].str.len() == 16].reset_index(drop=True)
    hashes = np.array([int(h, 16) for h in ok["dhash"]], dtype=np.uint64)
    pairs = []
    for start in range(0, len(hashes), chunk):
        block = hashes[start:start + chunk]
        xor = block[:, None] ^ hashes[None, :]
        dist = _POPCOUNT[xor.view(np.uint8)].reshape(xor.shape + (8,)).sum(axis=2)
        i, j = np.nonzero(dist <= max_bits)
        i = i + start
        keep = i < j
        pairs += [(a, b, int(dist[a - start, b])) for a, b in zip(i[keep], j[keep])]
    rows = [{"file_a": ok.at[a, "file"], "file_b": ok.at[b, "file"], "bits": d,
             "label_a": int(ok.at[a, "label"]), "label_b": int(ok.at[b, "label"]),
             "generator_a": ok.at[a, "generator"], "generator_b": ok.at[b, "generator"]} for a, b, d in pairs]
    out = pd.DataFrame(rows, columns=["file_a", "file_b", "bits", "label_a", "label_b", "generator_a", "generator_b"])
    out["kind"] = np.where(out["label_a"] != out["label_b"], "real-AI", "same label")
    return out.sort_values(["kind", "bits"]).reset_index(drop=True)


# --- metadata-only shortcut classifier -------------------------------------------

def shortcut_features(meta: pd.DataFrame) -> pd.DataFrame:
    """Features a detector could exploit without looking at content: file facts only."""
    X = pd.DataFrame(index=meta.index)
    for fmt in sorted(f for f in meta["format"].unique() if f):
        X[f"format={fmt}"] = (meta["format"] == fmt).astype(float)
    for mode in sorted(m for m in meta["mode"].unique() if m):
        X[f"mode={mode}"] = (meta["mode"] == mode).astype(float)
    X["log10 megapixels"] = np.log10(meta["megapixels"].clip(lower=1e-3))
    X["aspect"] = meta["aspect"]
    X["bits per pixel"] = meta["bits_per_pixel"]
    X["JPEG quality"] = meta["jpeg_quality"].fillna(-1)
    for name in ("4:4:4", "4:2:2", "4:2:0"):
        X[f"subsampling {name}"] = (meta["subsampling"] == name).astype(float)
    for col in ("progressive", "exif", "icc", "multiple_of_8", "multiple_of_64"):
        X[col.replace("_", " ")] = meta[col].astype(float)
    return X.fillna(0.0)


def single_feature_auc(meta: pd.DataFrame) -> pd.DataFrame:
    """How well each file fact alone separates AI from real (AUC, orientation-free: >= 0.5)."""
    from sklearn.metrics import roc_auc_score

    X, y = shortcut_features(meta), meta["label"].to_numpy()
    rows = []
    for col in X.columns:
        x = X[col].to_numpy()
        if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
            continue
        auc = roc_auc_score(y, x)
        rows.append({"feature": col, "auc": max(auc, 1 - auc),
                     "higher means": "AI" if auc >= 0.5 else "real",
                     "real mean": float(x[y == 0].mean()), "AI mean": float(x[y == 1].mean())})
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)


def fold_groups(meta: pd.DataFrame) -> np.ndarray:
    """Group ids for grouped CV: one group per AI generator; each real image its own group."""
    groups = np.empty(len(meta), dtype=object)
    for n, (label, gen) in enumerate(zip(meta["label"], meta["generator"])):
        groups[n] = f"ai:{gen}" if label == 1 else f"real:{n}"
    return groups


def threshold_at_fpr(real_scores: np.ndarray, fpr: float = OPERATING_FPR) -> float:
    """Lowest threshold with at most `fpr` of these real scores strictly above it."""
    return float(np.quantile(real_scores, 1 - fpr, method="higher"))


def cross_validate_shortcut(meta: pd.DataFrame, n_splits: int = 5, seed: int = 0, grouped: bool = True) -> dict:
    """Outer-only CV of a fixed metadata classifier: nothing is tuned, so no inner loop is needed.

    Per fold: fit on the training part, set the threshold at OPERATING_FPR on the
    training reals, then measure AUC, recall and the actual FPR on the test part.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    X, y = shortcut_features(meta).to_numpy(), meta["label"].to_numpy()
    counts = np.bincount(y, minlength=2)
    n_splits = min(n_splits, int(counts.min())) if counts.min() else 0
    if n_splits < 2:
        return {"error": "too few images of one label for cross-validation"}
    if grouped:
        n_ai_groups = meta.loc[meta["label"] == 1, "generator"].nunique()
        n_splits = min(n_splits, n_ai_groups)
        if n_splits < 2:
            return {"error": "grouped CV needs at least two AI generators"}
        splits = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, fold_groups(meta))
    else:
        splits = StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y)
    folds = []
    for train, test in splits:
        if len(np.unique(y[train])) < 2 or len(np.unique(y[test])) < 2:
            continue
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
        model.fit(X[train], y[train])
        train_scores, test_scores = model.predict_proba(X[train])[:, 1], model.predict_proba(X[test])[:, 1]
        cut = threshold_at_fpr(train_scores[y[train] == 0])
        pred = test_scores > cut
        folds.append({"auc": roc_auc_score(y[test], test_scores),
                      "recall_at_5pct_fpr": float(pred[y[test] == 1].mean()),
                      "actual_fpr": float(pred[y[test] == 0].mean()), "n_test": int(len(test))})
    if not folds:
        return {"error": "no fold had both labels"}
    df = pd.DataFrame(folds)
    return {"folds": folds, "n_splits": len(folds), "grouped": grouped,
            **{f"{k}_mean": float(df[k].mean()) for k in ("auc", "recall_at_5pct_fpr", "actual_fpr")},
            **{f"{k}_sd": float(df[k].std(ddof=1)) if len(df) > 1 else 0.0
               for k in ("auc", "recall_at_5pct_fpr", "actual_fpr")}}


# --- scores (optional) ----------------------------------------------------------------

def score_columns(pred: pd.DataFrame) -> list[tuple[str, str]]:
    """(model, column) pairs: every PROBE aggregation and the DinoLizer score."""
    out = []
    for model in sorted(pred["model"].unique()):
        sub = pred[pred["model"] == model]
        cols = [c for c in sub.columns if c.startswith("score_") and sub[c].notna().any()] or ["score"]
        out += [(model, c) for c in cols]
    return out


def confident_mistakes(pred: pd.DataFrame, model: str, column: str, n: int = 12) -> dict:
    """Highest-scoring real and lowest-scoring AI images, at the descriptive 5%-FPR threshold of this set."""
    sub = pred[(pred["model"] == model) & (pred["error"] == "")].copy()
    sub["value"] = pd.to_numeric(sub[column], errors="coerce")
    sub = sub.dropna(subset=["value"])
    real, ai = sub[sub["label"] == 0], sub[sub["label"] == 1]
    if real.empty or ai.empty:
        return {}
    cut = threshold_at_fpr(real["value"].to_numpy())
    recall_by_gen = (ai.assign(hit=ai["value"] > cut).groupby("generator")["hit"].agg(["mean", "size"])
                     .rename(columns={"mean": "recall", "size": "n"}).sort_values("recall"))
    return {"threshold": cut, "recall": float((ai["value"] > cut).mean()),
            "false_positives": real.nlargest(n, "value"), "misses": ai.nsmallest(n, "value"),
            "recall_by_generator": recall_by_gen}


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    """Counts of a binary decision: true/false positives/negatives (positive = AI)."""
    y, pred = np.asarray(y, dtype=bool), np.asarray(pred, dtype=bool)
    return {"tn": int((~y & ~pred).sum()), "fp": int((~y & pred).sum()),
            "fn": int((y & ~pred).sum()), "tp": int((y & pred).sum())}


def bootstrap_auc(y: np.ndarray, s: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the AUC, resampling real and AI images separately."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    real, ai = s[y == 0], s[y == 1]
    yy = np.r_[np.zeros(len(real)), np.ones(len(ai))]
    aucs = [roc_auc_score(yy, np.r_[rng.choice(real, len(real)), rng.choice(ai, len(ai))]) for _ in range(n)]
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def model_summary(pred: pd.DataFrame, seed: int = 0) -> list[dict]:
    """Per model, its default score: AUC with a bootstrap interval, and confusion matrices at the
    run's own threshold (the `prediction` column, upstream 0.5) and at the descriptive 5%-FPR threshold."""
    from sklearn.metrics import roc_auc_score
    out = []
    for model in sorted(pred["model"].unique()):
        sub = pred[(pred["model"] == model) & (pred["error"] == "")].dropna(subset=["score"])
        y, s = sub["label"].to_numpy(), sub["score"].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            continue
        cut = threshold_at_fpr(s[y == 0])
        out.append({"model": model, "n_real": int((y == 0).sum()), "n_ai": int((y == 1).sum()),
                    "auc": float(roc_auc_score(y, s)), "auc_ci": bootstrap_auc(y, s, seed=seed),
                    "at_default": confusion(y, sub["prediction"].to_numpy()),
                    "threshold_5pct": cut, "at_5pct": confusion(y, s > cut)})
    return out


# --- HTML -----------------------------------------------------------------------

CSS = """
.viz-root { color-scheme: light; --surface-1:#ffffff; --surface-2:#f5f5f4; --text-primary:#191919;
  --text-secondary:#666666; --grid:#e5e5e5; --series-1:#257de0; --series-2:#f47230;
  --cat-1:#257de0; --cat-2:#f47230; --cat-3:#00b894; --cat-4:#f2a600; --cat-5:#ee7fac; --cat-6:#8a8a8a; }
@media (prefers-color-scheme: dark) { :root .viz-root { color-scheme: dark; --surface-1:#191919; --surface-2:#232322;
  --text-primary:#efefef; --text-secondary:#9c9c9c; --grid:#333333; --series-1:#338ced; --series-2:#e76624;
  --cat-1:#338ced; --cat-2:#e76624; --cat-3:#00a888; --cat-4:#d28e05; --cat-5:#e24d8b; --cat-6:#7a7a7a; } }
body { margin:0; font:14px/1.5 system-ui, sans-serif; }
.viz-root { background:var(--surface-1); color:var(--text-primary); padding:24px 32px 64px; min-height:100vh; }
h1 { font-size:24px; margin:0 0 4px } h2 { font-size:19px; margin:40px 0 8px; border-top:1px solid var(--grid);
  padding-top:24px } h3 { font-size:15px; margin:24px 0 8px }
.muted { color:var(--text-secondary) } .warn { border-left:4px solid var(--series-2); padding:8px 12px;
  background:var(--surface-2); margin:12px 0 }
nav a { margin-right:14px; color:var(--text-primary) }
table { border-collapse:collapse; margin:8px 0 16px; font-variant-numeric:tabular-nums }
th, td { padding:4px 10px; border-bottom:1px solid var(--grid); text-align:right } th:first-child, td:first-child
  { text-align:left } th { color:var(--text-secondary); font-weight:600 }
.sheet { display:flex; flex-wrap:wrap; gap:8px } .sheet figure { margin:0; width:192px }
.sheet img { width:192px; height:192px; object-fit:contain; background:var(--surface-2); border-radius:4px; display:block }
.sheet figcaption { font-size:11px; color:var(--text-secondary); overflow-wrap:anywhere }
.pair { display:flex; gap:8px; margin:8px 0 16px; align-items:flex-start }
svg text { fill:var(--text-secondary); font-size:11px } svg .value { fill:var(--text-primary) }
.legend span { display:inline-flex; align-items:center; gap:6px; margin-right:16px; color:var(--text-primary) }
.legend i { width:12px; height:12px; border-radius:3px; display:inline-block }
.charts { display:flex; flex-wrap:wrap; gap:32px }
.cm { margin:0 } .cm figcaption { font-weight:600; margin-bottom:4px } .cm td { text-align:center; min-width:96px;
  padding:8px 12px; border:2px solid var(--surface-1) } .cm td.ok { background:color-mix(in srgb, var(--cat-3) 22%,
  var(--surface-1)) } .cm td.bad { background:color-mix(in srgb, var(--series-2) 22%, var(--surface-1)) }
"""


def esc(value) -> str:
    return html.escape(str(value))


def fmt_pct(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def thumbnail(path: Path, px: int = THUMB_PX) -> str:
    """data: URI of a small JPEG thumbnail (re-encoded for display only)."""
    try:
        with Image.open(path) as image:
            image.draft("RGB", (px * 2, px * 2))
            image.seek(0)
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((px, px))
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001
        return ""


def figure(root: Path, row, extra: str = "") -> str:
    src = thumbnail(root / row["file"])
    size = f"{int(row['width'])}×{int(row['height'])}" if pd.notna(row.get("width")) else ""
    caption = " · ".join(x for x in (LABEL_NAMES.get(int(row["label"]), ""), str(row["generator"]),
                                     str(row.get("format", "")), size, extra) if x)
    img = f'<img src="{src}" alt="{esc(row["file"])}" loading="lazy">' if src else "<div>(unreadable)</div>"
    return f'<figure title="{esc(row["file"])}">{img}<figcaption>{esc(caption)}</figcaption></figure>'


def contact_sheet(root: Path, rows: pd.DataFrame, extra=None) -> str:
    figs = [figure(root, r, extra(r) if extra else "") for _, r in rows.iterrows()]
    return f'<div class="sheet">{"".join(figs)}</div>'


def table(df: pd.DataFrame, pct: tuple[str, ...] = (), digits: int = 3) -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in pct:
                v = fmt_pct(v)
            elif isinstance(v, float):
                v = "–" if math.isnan(v) else f"{v:.{digits}g}"
            cells.append(f"<td>{esc(v)}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def legend_labels() -> str:
    return ('<div class="legend"><span><i style="background:var(--series-1)"></i>real</span>'
            '<span><i style="background:var(--series-2)"></i>AI</span></div>')


def histogram_svg(meta: pd.DataFrame, column: str, title: str, bins: np.ndarray, unit: str = "",
                  log: bool = False) -> str:
    """Small multiples: one row of bars per label, height = share of that label's images per bin."""
    width, row_h, left, top = 420, 70, 44, 18
    n = len(bins) - 1
    bar_w = (width - left) / n
    rows_svg = []
    shares = {}
    for label in (0, 1):
        values = meta.loc[meta["label"] == label, column].dropna().to_numpy(dtype=float)
        if log:
            values = np.log10(np.clip(values, 1e-6, None))
        counts, _ = np.histogram(np.clip(values, bins[0], bins[-1]), bins=bins)
        shares[label] = counts / max(1, counts.sum())
    peak = max(1e-9, max(s.max() for s in shares.values()))
    for k, label in enumerate((0, 1)):
        y0 = top + k * (row_h + 16)
        colour = "var(--series-1)" if label == 0 else "var(--series-2)"
        rows_svg.append(f'<text x="0" y="{y0 + row_h / 2 + 4}">{LABEL_NAMES[label]}</text>')
        rows_svg.append(f'<line x1="{left}" x2="{width}" y1="{y0 + row_h}" y2="{y0 + row_h}" stroke="var(--grid)"/>')
        for b in range(n):
            share = shares[label][b]
            if share <= 0:
                continue
            h = max(1.0, share / peak * row_h)
            lo, hi = bins[b], bins[b + 1]
            rng = f"{10 ** lo:.3g}–{10 ** hi:.3g}" if log else f"{lo:.3g}–{hi:.3g}"
            rows_svg.append(
                f'<rect x="{left + b * bar_w + 1:.1f}" y="{y0 + row_h - h:.1f}" width="{max(1.0, bar_w - 2):.1f}" '
                f'height="{h:.1f}" rx="2" fill="{colour}"><title>{LABEL_NAMES[label]}: {share * 100:.1f}% '
                f'of images in {rng}{unit}</title></rect>')
    axis_y = top + 2 * (row_h + 16)
    ticks = []
    for b in range(0, n + 1, max(1, n // 6)):
        value = 10 ** bins[b] if log else bins[b]
        ticks.append(f'<text x="{left + b * bar_w:.1f}" y="{axis_y}" text-anchor="middle">{value:.3g}</text>')
    return (f'<figure style="margin:0"><figcaption><b>{esc(title)}</b> <span class="muted">(share of each '
            f'label per bin; hover for values)</span></figcaption><svg width="{width + 10}" height="{axis_y + 6}" '
            f'role="img" aria-label="{esc(title)}">{"".join(rows_svg)}{"".join(ticks)}</svg></figure>')


def share_bars_svg(meta: pd.DataFrame, column: str, title: str, max_categories: int = 5) -> str:
    """100% stacked bar per label: share of each category (format, mode, ...), direct-labelled."""
    top_cats = meta[column].replace("", "(none)").value_counts().index[:max_categories].tolist()
    cats = top_cats + (["Other"] if meta[column].replace("", "(none)").nunique() > max_categories else [])
    width, bar_h, left = 420, 26, 44
    parts, legend = [], []
    for k, c in enumerate(cats):
        legend.append(f'<span><i style="background:var(--cat-{min(k + 1, 6)})"></i>{esc(c)}</span>')
    for row, label in enumerate((0, 1)):
        vals = meta.loc[meta["label"] == label, column].replace("", "(none)")
        vals = vals.where(vals.isin(top_cats), "Other")
        shares = vals.value_counts(normalize=True)
        y = 8 + row * (bar_h + 12)
        parts.append(f'<text x="0" y="{y + bar_h / 2 + 4}">{LABEL_NAMES[label]}</text>')
        x = left
        for k, c in enumerate(cats):
            s = float(shares.get(c, 0.0))
            if s <= 0:
                continue
            w = s * (width - left)
            parts.append(f'<rect x="{x:.1f}" y="{y}" width="{max(1.0, w - 2):.1f}" height="{bar_h}" rx="3" '
                         f'fill="var(--cat-{min(k + 1, 6)})"><title>{LABEL_NAMES[label]}: {esc(c)} '
                         f'{s * 100:.1f}%</title></rect>')
            if w > 46:
                parts.append(f'<text class="value" x="{x + 6:.1f}" y="{y + bar_h / 2 + 4}">{s * 100:.0f}%</text>')
            x += w
    height = 8 + 2 * (bar_h + 12)
    return (f'<figure style="margin:0"><figcaption><b>{esc(title)}</b></figcaption><div class="legend">'
            f'{"".join(legend)}</div><svg width="{width + 10}" height="{height}" role="img" '
            f'aria-label="{esc(title)}">{"".join(parts)}</svg></figure>')


def confusion_html(c: dict, title: str) -> str:
    """2x2 confusion matrix: rows = truth, columns = decision; each cell shows count and share of its row."""
    def cell(n: int, row_total: int, correct: bool) -> str:
        cls = "ok" if correct else "bad"
        return f'<td class="{cls}"><b>{n}</b><br><span class="muted">{fmt_pct(n / row_total) if row_total else "–"}</span></td>'
    real, ai = c["tn"] + c["fp"], c["fn"] + c["tp"]
    return (f'<figure class="cm"><figcaption>{title}</figcaption><table><thead><tr><th></th>'
            f'<th>called real</th><th>called AI</th></tr></thead><tbody>'
            f'<tr><th>real ({real})</th>{cell(c["tn"], real, True)}{cell(c["fp"], real, False)}</tr>'
            f'<tr><th>AI ({ai})</th>{cell(c["fn"], ai, False)}{cell(c["tp"], ai, True)}</tr>'
            f'</tbody></table></figure>')


def summary_section(summary: list[dict], cv: dict) -> str:
    """Top-of-report answer: AUC per model and its confusion matrices."""
    rows = []
    for m in summary:
        d, f = m["at_default"], m["at_5pct"]
        rows.append({"model": m["model"], "AUC": f"{m['auc']:.3f}",
                     "95% interval": f"{m['auc_ci'][0]:.3f}–{m['auc_ci'][1]:.3f}",
                     "recall at 0.5": fmt_pct(d["tp"] / max(1, d["tp"] + d["fn"])),
                     "FPR at 0.5": fmt_pct(d["fp"] / max(1, d["fp"] + d["tn"])),
                     "recall at 5% FPR": fmt_pct(f["tp"] / max(1, f["tp"] + f["fn"]))})
    if cv and "auc_mean" in cv:
        rows.append({"model": "file facts only (shortcut)", "AUC": f"{cv['auc_mean']:.3f}",
                     "95% interval": f"± {cv['auc_sd']:.3f} (sd over folds)", "recall at 0.5": "–",
                     "FPR at 0.5": "–", "recall at 5% FPR": fmt_pct(cv["recall_at_5pct_fpr_mean"])})
    parts = ['<h2 id="summary">Summary</h2>',
             '<p>AUC: how well a score ranks AI above real (1.0 = perfect, 0.5 = chance). PROBE uses its default '
             'score (mean over tiles). <b>Recall</b> = share of AI images caught; <b>FPR</b> = share of real images '
             'wrongly flagged. 0.5 is the upstream threshold.</p>', table(pd.DataFrame(rows))]
    for m in summary:
        parts.append(f'<h3>{esc(m["model"])}</h3><div class="charts">')
        parts.append(confusion_html(m["at_default"], "At the upstream threshold 0.5"))
        parts.append(confusion_html(m["at_5pct"], f"At 5% FPR (threshold {m['threshold_5pct']:.3f}, descriptive)"))
        parts.append("</div>")
    parts.append('<p class="muted">The 0.5 results are honest: that threshold was fixed in advance. The 5% FPR '
                 'threshold is chosen and measured on these same images, so it is optimistic; the nested '
                 'cross-validation gives the honest number. The 95% interval is a bootstrap over these images. '
                 'If the shortcut row is as high as a model, these scores do not yet show that the model detects '
                 'AI rather than file format or size (see Findings).</p>')
    return "".join(parts)


def crosstab(meta: pd.DataFrame, column: str) -> pd.DataFrame:
    tab = pd.crosstab(meta[column].replace("", "(none)"), meta["label"].map(LABEL_NAMES), normalize="columns")
    return tab.reindex(columns=["real", "AI"]).fillna(0.0).reset_index().rename(columns={column: column})


def summary_findings(meta: pd.DataFrame, single: pd.DataFrame, dupes: pd.DataFrame, cv: dict) -> list[str]:
    """Plain-language findings computed from this data (not a fixed text)."""
    out = []
    real, ai = meta[meta["label"] == 0], meta[meta["label"] == 1]
    for fmt in meta["format"].value_counts().index[:3]:
        r, a = (real["format"] == fmt).mean(), (ai["format"] == fmt).mean()
        if abs(r - a) >= 0.2:
            out.append(f"<b>File format:</b> {fmt_pct(a)} of AI images are {esc(fmt)}, against {fmt_pct(r)} of real "
                       f"images. A detector can partly separate the labels by format alone.")
    if not real.empty and not ai.empty:
        mr, ma = real["megapixels"].median(), ai["megapixels"].median()
        if max(mr, ma) / max(1e-9, min(mr, ma)) >= 1.5:
            out.append(f"<b>Resolution:</b> median {ma:.2g} MP for AI against {mr:.2g} MP for real. Both models "
                       f"analyse the full resolution, so size also changes how many tiles/windows they see.")
        m64r, m64a = real["multiple_of_64"].mean(), ai["multiple_of_64"].mean()
        if abs(m64r - m64a) >= 0.2:
            out.append(f"<b>Dimensions:</b> {fmt_pct(m64a)} of AI images have both sides a multiple of 64 (typical "
                       f"generator output), against {fmt_pct(m64r)} of real images.")
        er, ea = real["exif"].mean(), ai["exif"].mean()
        if abs(er - ea) >= 0.2:
            out.append(f"<b>EXIF:</b> {fmt_pct(er)} of real images carry EXIF metadata, against {fmt_pct(ea)} of AI "
                       f"images. The models ignore metadata, but other detectors may not.")
    if not single.empty:
        best = single.iloc[0]
        out.append(f"<b>Strongest single file fact:</b> {esc(best['feature'])} separates AI from real with AUC "
                   f"{best['auc']:.2f} (0.5 = no information).")
    if cv and "auc_mean" in cv:
        out.append(f"<b>Shortcut classifier</b> (file facts only, grouped by generator): AUC {cv['auc_mean']:.2f} "
                   f"± {cv['auc_sd']:.2f}, recall {fmt_pct(cv['recall_at_5pct_fpr_mean'])} at a 5% false positive "
                   f"rate. Model scores close to this are not evidence of real AI detection.")
    cross = dupes[dupes["kind"] == "real-AI"] if not dupes.empty else dupes
    if len(cross):
        out.append(f"<b>Near-duplicates across labels:</b> {len(cross)} real/AI pairs look almost identical "
                   f"(dHash ≤ {DUPLICATE_BITS} bits). Edited images and their sources, or label errors.")
    return out


STATIC_CAVEATS = [
    "<b>No car damage.</b> These are general benchmarks (people, scenes, objects). Performance on claim photos "
    "can differ in either direction; the car-damage set is the target-domain check.",
    "<b>Generators from the past.</b> Each benchmark covers the generators available when it was built. New "
    "generators appear every few months; grouped cross-validation (unseen generator) estimates that loss.",
    "<b>Possible training overlap.</b> If a model was trained on (part of) a benchmark or the same generators, "
    "its score there is optimistic. Check the PROBE and DinoLizer papers' training data before comparing.",
    "<b>Fully generated vs edited.</b> The benchmark labels are image-level (real/AI). DinoLizer is built for "
    "edited regions; its image score is a proxy. Edited claim photos (added damage) are the harder case.",
    "<b>Label noise.</b> Scraped sources (e.g. OpenFake Reddit) can contain mislabelled images; inspect the "
    "confident mistakes before trusting the error rates.",
    "<b>Licence.</b> CC BY-NC / BY-NC-SA: internal research only. This report embeds thumbnails: keep it on "
    "this machine, do not share or publish it.",
]


def render(meta: pd.DataFrame, root: Path, dupes: pd.DataFrame, single: pd.DataFrame, cv_grouped: dict,
           cv_random: dict, scores: list[tuple[str, str, dict]], per_group: int, seed: int,
           benchmarks: list[str], log=print, summary: list[dict] | None = None) -> str:
    rng = np.random.default_rng(seed)
    ok = meta[meta["error"] == ""]
    counts = (meta.groupby(["benchmark", "label"]).size().unstack(fill_value=0)
              .rename(columns=LABEL_NAMES).reindex(columns=["real", "AI"], fill_value=0).reset_index())
    gens = (meta.groupby(["label", "generator"]).size().reset_index(name="images")
            .assign(label=lambda d: d["label"].map(LABEL_NAMES)).sort_values(["label", "images"],
                                                                               ascending=[True, False]))
    parts = [f'<h1>Benchmark data report: {esc(", ".join(benchmarks))}</h1>',
             f'<p class="muted">{len(meta)} images · generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC · '
             f'sample seed {seed}</p>',
             '<div class="warn"><b>Local only.</b> The benchmark licences are non-commercial (CC BY-NC / BY-NC-SA). '
             'This page embeds thumbnails of the images: do not share or publish it.</div>',
             '<nav>' + ('<a href="#summary">Summary</a>' if summary else "") +
             '<a href="#findings">Findings</a><a href="#sheets">Images</a><a href="#metadata">File facts</a>'
             '<a href="#shortcut">Shortcut test</a><a href="#duplicates">Near-duplicates</a>'
             + ('<a href="#scores">Scores</a>' if scores else "") + '<a href="#caveats">Caveats</a></nav>']

    if summary:
        parts.append(summary_section(summary, cv_grouped))
    findings = summary_findings(ok, single, dupes, cv_grouped)
    parts.append('<h2 id="findings">Findings from this data</h2>')
    parts.append("<ul>" + "".join(f"<li>{f}</li>" for f in findings) + "</ul>" if findings
                 else '<p class="muted">No large differences in file facts between real and AI images.</p>')
    parts += ["<h3>Images per benchmark</h3>", table(counts), "<h3>Generators</h3>", table(gens)]
    if (meta["error"] != "").any():
        parts.append(f'<p class="warn">{int((meta["error"] != "").sum())} files could not be read; they are left '
                     f'out of every table and chart.</p>')

    log("  contact sheets")
    parts.append('<h2 id="sheets">What the images look like</h2><p class="muted">Random samples (fixed seed). '
                 'Hover a thumbnail for its file name.</p>')
    for bench in benchmarks:
        for label in (0, 1):
            group = ok[(ok["benchmark"] == bench) & (ok["label"] == label)]
            if group.empty:
                continue
            pick = group.iloc[np.sort(rng.choice(len(group), min(per_group, len(group)), replace=False))]
            parts.append(f"<h3>{esc(bench)} · {LABEL_NAMES[label]} ({len(group)} images)</h3>")
            parts.append(contact_sheet(root, pick))
    ai_gens = ok[ok["label"] == 1]["generator"].value_counts()
    if len(ai_gens) > 1:
        parts.append("<h3>Per AI generator</h3>")
        n_each = max(4, per_group // 3)
        for gen, n in ai_gens.items():
            group = ok[(ok["label"] == 1) & (ok["generator"] == gen)]
            pick = group.iloc[np.sort(rng.choice(len(group), min(n_each, len(group)), replace=False))]
            parts.append(f"<h3 class='muted'>{esc(gen)} ({n} images)</h3>")
            parts.append(contact_sheet(root, pick))

    parts.append('<h2 id="metadata">File facts: how real and AI differ besides being real or AI</h2>')
    parts.append(legend_labels())
    mp_bins = np.linspace(-1.5, 2.0, 22)
    bpp_bins = np.linspace(-1.5, 1.5, 22)
    q_bins = np.linspace(40, 100, 25)
    aspect_bins = np.linspace(1.0, 3.0, 21)
    parts.append('<div class="charts">')
    parts.append(share_bars_svg(ok, "format", "File format"))
    parts.append(share_bars_svg(ok, "mode", "Colour mode"))
    parts.append(histogram_svg(ok, "megapixels", "Resolution (megapixels, log scale)", mp_bins, " MP", log=True))
    parts.append(histogram_svg(ok, "bits_per_pixel", "Compression (bits per pixel, log scale)", bpp_bins,
                               " bpp", log=True))
    parts.append(histogram_svg(ok[ok["format"] == "JPEG"], "jpeg_quality", "Estimated JPEG quality (JPEG only)",
                               q_bins))
    parts.append(histogram_svg(ok, "aspect", "Aspect ratio (long / short side)", aspect_bins))
    parts.append("</div>")
    parts.append("<h3>The same as tables (share of each label)</h3><div class='charts'>")
    for col in ("format", "mode", "subsampling"):
        parts.append(table(crosstab(ok, col), pct=("real", "AI")))
    facts = {"EXIF present": ok["exif"], "camera make/model in EXIF": ok["camera"] != "",
             "ICC profile": ok["icc"], "progressive JPEG": ok["progressive"],
             "sides multiple of 8": ok["multiple_of_8"], "sides multiple of 64": ok["multiple_of_64"]}
    flags = pd.DataFrame([{"fact": name, "real": flag[ok["label"] == 0].mean(), "AI": flag[ok["label"] == 1].mean()}
                          for name, flag in facts.items()])
    parts.append(table(flags, pct=("real", "AI")))
    medians = pd.DataFrame([{"median": name, "real": ok.loc[ok["label"] == 0, col].median(),
                             "AI": ok.loc[ok["label"] == 1, col].median()}
                            for name, col in (("megapixels", "megapixels"), ("bits per pixel", "bits_per_pixel"),
                                              ("JPEG quality (JPEG only)", "jpeg_quality"),
                                              ("aspect ratio", "aspect"))])
    parts.append(table(medians) + "</div>")
    cams = ok[ok["camera"] != ""].groupby(["label", "camera"]).size().reset_index(name="images")
    if len(cams):
        cams = cams.assign(label=cams["label"].map(LABEL_NAMES)).sort_values("images", ascending=False).head(15)
        parts += ["<h3>Most common cameras in EXIF</h3>", table(cams)]

    parts.append('<h2 id="shortcut">Shortcut test: file facts only, no pixels</h2>')
    parts.append('<p>A gradient-boosting classifier that sees only the file facts above (format, size, JPEG '
                 'quality, EXIF, dimensions), never the image content. Cross-validated: each fold sets its '
                 'threshold at a 5% false positive rate on its training reals and is measured on unseen images. '
                 'If it scores well, the benchmark rewards things other than detecting AI, and model scores '
                 'need to be compared with it.</p>')
    cv_rows = []
    for name, cv in (("grouped by generator (unseen generator)", cv_grouped), ("random stratified", cv_random)):
        if "error" in cv:
            cv_rows.append({"folds": name, "AUC": float("nan"), "recall at 5% FPR": float("nan"),
                            "actual FPR": float("nan"), "note": cv["error"]})
        else:
            cv_rows.append({"folds": f"{name}, {cv['n_splits']} folds",
                            "AUC": f"{cv['auc_mean']:.3f} ± {cv['auc_sd']:.3f}",
                            "recall at 5% FPR": f"{fmt_pct(cv['recall_at_5pct_fpr_mean'])} ± "
                                                f"{fmt_pct(cv['recall_at_5pct_fpr_sd'])}",
                            "actual FPR": f"{fmt_pct(cv['actual_fpr_mean'])} ± {fmt_pct(cv['actual_fpr_sd'])}",
                            "note": ""})
    parts.append(table(pd.DataFrame(cv_rows)))
    if not single.empty:
        parts += ["<h3>Each file fact on its own</h3><p class='muted'>AUC of one fact as a score "
                  "(0.5 = no information, 1.0 = separates perfectly). Descriptive, on all images.</p>",
                  table(single.head(15))]

    parts.append('<h2 id="duplicates">Near-duplicates</h2>')
    parts.append(f'<p class="muted">Pairs whose 64-bit difference hash differs in at most {DUPLICATE_BITS} bits: '
                 'the same picture rescaled or recompressed. Pairs across labels are the important ones.</p>')
    if dupes.empty:
        parts.append("<p>None found.</p>")
    else:
        summary = dupes.groupby("kind").size().reset_index(name="pairs")
        parts.append(table(summary))
        by_file = ok.set_index("file")
        for kind in ("real-AI", "same label"):
            shown = dupes[dupes["kind"] == kind].head(12)
            if shown.empty:
                continue
            parts.append(f"<h3>{kind} (first {len(shown)})</h3>")
            for _, p in shown.iterrows():
                a, b = by_file.loc[p["file_a"]], by_file.loc[p["file_b"]]
                parts.append('<div class="pair sheet">' + figure(root, {**a, "file": p["file_a"]}) +
                             figure(root, {**b, "file": p["file_b"]}, f"{p['bits']} bits apart") + "</div>")

    if scores:
        log("  score sections")
        parts.append('<h2 id="scores">Model scores: the most confident mistakes</h2>')
        parts.append('<p>Per score, the threshold is set at a 5% false positive rate on <i>all</i> real images '
                     'of this set. That is descriptive (chosen and measured on the same images), not an estimate: '
                     'the nested cross-validation gives the honest numbers. Shown are the real images with the '
                     'highest scores (false alarms) and the AI images with the lowest (missed).</p>')
        overview = pd.DataFrame([{"model": m, "score": c.replace("score_", ""), "threshold": s["threshold"],
                                  "recall at 5% FPR (descriptive)": s["recall"]} for m, c, s in scores])
        parts.append(table(overview, pct=("recall at 5% FPR (descriptive)",)))
        for model, column, s in scores:
            label = f"{model} · {column.replace('score_', '')}"
            parts.append(f"<h3>{esc(label)}: threshold {s['threshold']:.3f}, recall {fmt_pct(s['recall'])}</h3>")
            gen = s["recall_by_generator"].reset_index()
            parts.append(table(gen, pct=("recall",)))
            for title, rows in (("Real images with the highest scores", s["false_positives"]),
                                ("AI images with the lowest scores", s["misses"])):
                merged = rows.merge(meta[["file", "width", "height", "format"]], on="file", how="left",
                                    suffixes=("_pred", ""))
                parts.append(f"<p class='muted'>{title}</p>")
                parts.append(contact_sheet(root, merged, extra=lambda r: f"score {r['value']:.3f}"))

    parts.append('<h2 id="caveats">Caveats of these benchmarks</h2>')
    parts.append("<ul>" + "".join(f"<li>{c}</li>" for c in STATIC_CAVEATS) + "</ul>")
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>Benchmark data report</title>'
            f'<style>{CSS}</style></head><body><main class="viz-root">{"".join(parts)}</main></body></html>')


# --- CLI ------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, name in (("core", "OpenFake Core"), ("reddit", "OpenFake Reddit"), ("cf", "CommunityForensics")):
        parser.add_argument(f"--{key}", action="store_true", help=f"include {name} (default: all downloaded)")
    parser.add_argument("--limit", type=int, help="stratified sample of N images per benchmark (as evaluation.benchmark)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--root", type=Path, default=bm.DEFAULT_ROOT, help="folder with labels.csv and images/")
    parser.add_argument("--predictions", type=Path, help="predictions.csv of an evaluation.benchmark run")
    parser.add_argument("--out", type=Path, help="report folder (default results/data-report-<UTC>)")
    parser.add_argument("--per-group", type=int, default=24, help="thumbnails per benchmark and label")
    parser.add_argument("--refresh", action="store_true", help="re-measure every file instead of using metadata.csv")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        items = bm.read_labels(args.root)
    except bm.BenchmarkError as exc:
        print(exc, file=sys.stderr)
        return 1
    wanted = [k for k in bm.ORDER if getattr(args, k)]
    present = [k for k in bm.ORDER if any(i.benchmark == k for i in items)]
    benchmarks = [k for k in (wanted or present) if k in present]
    if not benchmarks:
        print(f"none of {wanted or list(bm.ORDER)} in {args.root / 'labels.csv'}", file=sys.stderr)
        return 1
    items = bm.select(items, benchmarks, args.limit, args.seed)
    pred = None
    if args.predictions:
        pred = bm.load_predictions(args.predictions)
        scored = set(pred["file"])
        items = [i for i in items if i.file in scored] or items
    out = args.out or args.root / "results" / f"data-report-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} images from {', '.join(benchmarks)} -> {out}")
    meta = collect_metadata(items, args.root, out / "metadata.csv", args.refresh)
    ok = meta[meta["error"] == ""].reset_index(drop=True)
    print("  near-duplicates")
    dupes = near_duplicates(ok)
    print("  shortcut test")
    single = single_feature_auc(ok)
    cv_grouped = cross_validate_shortcut(ok, seed=args.seed, grouped=True)
    cv_random = cross_validate_shortcut(ok, seed=args.seed, grouped=False)
    scores, summary = [], None
    if pred is not None:
        summary = model_summary(pred, seed=args.seed)
        for model, column in score_columns(pred):
            s = confident_mistakes(pred, model, column)
            if s:
                scores.append((model, column, s))
    page = render(meta, args.root, dupes, single, cv_grouped, cv_random, scores, args.per_group, args.seed,
                  benchmarks, summary=summary)
    (out / "index.html").write_text(page, encoding="utf-8")
    dupes.to_csv(out / "near_duplicates.csv", index=False)
    print(f"written: {out / 'index.html'} ({len(page) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
