import json

import numpy as np
import pandas as pd
import pytest

from evaluation import benchmark as bm
from evaluation import nested_cv as ncv


def _wide(n_real=60, n_gen=6, per_gen=10, seed=0):
    """Synthetic scores: probe_mean separates perfectly, dinolizer is noise."""
    rng = np.random.default_rng(seed)
    rows = [{"file": f"real-{i:03d}.jpg", "label": 0, "generator": "camera"} for i in range(n_real)]
    rows += [{"file": f"ai-{g}-{i:02d}.png", "label": 1, "generator": f"gen{g}"}
             for g in range(n_gen) for i in range(per_gen)]
    df = pd.DataFrame(rows)
    y = df["label"].to_numpy()
    df["probe_mean"] = np.where(y == 1, rng.uniform(0.6, 1.0, len(df)), rng.uniform(0.0, 0.4, len(df)))
    df["probe_max_all"] = rng.uniform(0, 1, len(df))
    df["dinolizer"] = rng.uniform(0, 1, len(df))
    return df


def test_grouped_outer_folds_keep_each_generator_in_one_test_fold():
    df = _wide()
    seen = {}
    for f, (tr, te) in enumerate(ncv.splits(df, 5, 0, grouped=True)):
        assert not set(tr) & set(te)
        for gen in df.iloc[te].query("label == 1")["generator"].unique():
            assert gen not in seen
            seen[gen] = f
        assert not set(df.iloc[tr]["generator"]) & set(df.iloc[te].query("label == 1")["generator"])
    assert len(seen) == 6


def test_threshold_comes_from_training_reals_only():
    df = _wide()
    train, test = df.iloc[::2], df.iloc[1::2].copy()
    test["probe_mean"] = 0.99                                         # test reals now look like AI
    res = ncv.evaluate(ncv.Candidate("probe_mean", ("probe_mean",)), train, test)
    assert res["threshold"] < 0.5                                     # set on the training reals, not on test
    assert res["fp"] == (test["label"] == 0).sum()


def test_inner_loop_selects_the_informative_score():
    df = _wide()
    best, means = ncv.select(ncv.candidates(df), df, 4, 0, grouped=True)
    assert best.name in ("probe_mean", "fusion: probe_mean + dinolizer", "fusion: all scores")
    assert means["probe_mean"][0] == pytest.approx(1.0)
    assert means["dinolizer"][0] < 0.5


def test_nested_cv_estimates_and_keeps_fpr_near_target():
    df = _wide()
    folds, oof = ncv.nested_cv(df, outer=5, inner=4, repeats=2, grouped=True, log=lambda *_: None)
    summary = ncv.summarise(folds).set_index(["folds", "pipeline"])
    sel = summary.loc[("grouped", "selected (nested)")]
    assert sel["recall_mean"] == pytest.approx(1.0)
    assert sel["fpr_mean"] <= 0.15
    assert summary.loc[("grouped", "dinolizer")]["auc_mean"] < 0.75
    assert sorted(oof["file"]) == sorted(df["file"])                  # first repeat: every image tested once


def test_wilson_interval():
    lo, hi = ncv.wilson(5, 100)
    assert 0.02 < lo < 0.05 < hi < 0.12
    assert ncv.wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-12)


def test_wide_drops_images_without_every_score():
    rows = []
    for i, (label, gen) in enumerate([(0, "camera")] * 3 + [(1, "genA")] * 3):
        for model in ("probe", "dinolizer"):
            rows.append({**{c: "" for c in bm.PRED_COLUMNS}, "model": model, "file": f"f{i}.jpg", "label": label,
                         "generator": gen, "score": 0.5, "score_mean": 0.5 if model == "probe" else "",
                         "error": "boom" if (i == 0 and model == "dinolizer") else ""})
    pred = pd.DataFrame(rows, columns=bm.PRED_COLUMNS)
    pred = pred.apply(lambda c: pd.to_numeric(c, errors="coerce") if c.name in bm.NUMERIC_COLUMNS else c)
    df, dropped = ncv.wide(pred)
    assert dropped == 1 and "f0.jpg" not in set(df["file"])
    assert {"probe_mean", "dinolizer"} <= set(df.columns)


def test_main_end_to_end(tmp_path):
    df = _wide()
    rows = []
    for r in df.itertuples():
        base = {**{c: "" for c in bm.PRED_COLUMNS}, "benchmark": "core", "file": r.file, "label": r.label,
                "generator": r.generator, "format": "JPEG", "error": ""}
        rows.append({**base, "model": "probe", "score": r.probe_mean, "prediction": int(r.probe_mean >= 0.5),
                     "score_mean": r.probe_mean, "score_max_all": r.probe_max_all})
        rows.append({**base, "model": "dinolizer", "score": r.dinolizer, "prediction": int(r.dinolizer >= 0.5)})
    path = tmp_path / "predictions.csv"
    pd.DataFrame(rows, columns=bm.PRED_COLUMNS).to_csv(path, index=False)
    assert ncv.main([str(path), "--repeats", "2"]) == 0
    out = tmp_path / "nested-cv"
    page = (out / "index.html").read_text()
    for text in ("selected (nested)", "called AI", "Upstream baseline", "What the inner loop selected", "Local only"):
        assert text in page
    summary = json.loads((out / "summary.json").read_text())
    assert {s["folds"] for s in summary["summary"]} == {"grouped", "random"}
    assert (out / "folds.csv").exists() and (out / "oof.csv").exists()


def test_main_missing_file(tmp_path, capsys):
    assert ncv.main([str(tmp_path / "nope.csv")]) == 1
