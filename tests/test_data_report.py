import csv

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from evaluation import benchmark as bm
from evaluation import data_report as dr


def _noise(rng, w, h):
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def _camera_exif():
    exif = Image.Exif()
    exif[0x010F], exif[0x0110] = "Canon", "EOS 5D"
    return exif


def make_confounded(root, n_real=30, n_ai=30, generators=("genA", "genB", "genC <x>")):
    """Real = JPEG with camera EXIF at odd sizes; AI = PNG 512x512. Plus one real/AI near-duplicate pair."""
    rng = np.random.default_rng(0)
    folder = root / "images" / "core"
    folder.mkdir(parents=True)
    rows = []
    for i in range(n_real):
        path = folder / f"real-{i:03d}.jpg"
        _noise(rng, 600 + 7 * i, 450 + 3 * i).save(path, quality=90, exif=_camera_exif())
        rows.append(("real", "real", path))
    for i in range(n_ai):
        path = folder / f"ai-{i:03d}.png"
        _noise(rng, 512, 512).save(path)
        rows.append(("ai", generators[i % len(generators)], path))
    # an "AI" copy of real-000: same picture, rescaled and saved as PNG
    with Image.open(folder / "real-000.jpg") as src:
        src.resize((300, 225)).save(folder / "ai-dup.png")
    rows.append(("ai", generators[0], folder / "ai-dup.png"))
    with (root / "labels.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["benchmark", "file", "label", "label_raw", "generator",
                                                "source_parquet", "row"])
        writer.writeheader()
        for n, (label, gen, path) in enumerate(rows):
            writer.writerow({"benchmark": "core", "file": path.relative_to(root).as_posix(), "label": label,
                             "label_raw": label, "generator": gen, "source_parquet": "datasets/core/x.parquet",
                             "row": n})
    return root


@pytest.mark.parametrize("quality", [30, 75, 95])
def test_jpeg_quality_estimate_matches_the_encoder(tmp_path, quality):
    path = tmp_path / "x.jpg"
    _noise(np.random.default_rng(1), 64, 64).save(path, quality=quality)
    with Image.open(path) as image:
        assert dr.jpeg_quality(image) == quality


def test_metadata_of_jpeg_and_png(tmp_path):
    rng = np.random.default_rng(2)
    _noise(rng, 600, 451).save(tmp_path / "a.jpg", quality=90, exif=_camera_exif())
    _noise(rng, 512, 512).save(tmp_path / "b.png")
    a, b = dr.image_metadata(tmp_path / "a.jpg"), dr.image_metadata(tmp_path / "b.png")
    assert a["format"] == "JPEG" and a["jpeg_quality"] == 90 and a["exif"] and a["camera"] == "Canon EOS 5D"
    assert a["subsampling"] == "4:2:0" and not a["multiple_of_64"] and a["error"] == ""
    assert b["format"] == "PNG" and b["jpeg_quality"] is None and not b["exif"] and b["multiple_of_64"]
    assert len(a["dhash"]) == 16 and a["dhash"] != b["dhash"]


def test_unreadable_file_is_reported_not_raised(tmp_path):
    (tmp_path / "bad.jpg").write_bytes(b"not an image")
    assert dr.image_metadata(tmp_path / "bad.jpg")["error"]


def test_threshold_keeps_at_most_the_target_fpr():
    real = np.arange(100, dtype=float)
    cut = dr.threshold_at_fpr(real, 0.05)
    assert (real > cut).mean() <= 0.05 and (real > cut - 1).mean() > 0.04


@pytest.fixture
def confounded(tmp_path):
    root = make_confounded(tmp_path)
    items = bm.read_labels(root)
    meta = dr.collect_metadata(items, root, root / "metadata.csv", log=lambda *a: None)
    return root, items, meta


def test_metadata_cache_is_reused(confounded):
    root, items, meta = confounded
    again = dr.collect_metadata(items, root, root / "metadata.csv", log=lambda *a: None)
    pd.testing.assert_frame_equal(meta, again)


def test_real_ai_near_duplicate_is_found(confounded):
    _, _, meta = confounded
    dupes = dr.near_duplicates(meta)
    cross = dupes[dupes["kind"] == "real-AI"]
    assert {frozenset((r.file_a, r.file_b)) for r in cross.itertuples()} == {
        frozenset(("images/core/real-000.jpg", "images/core/ai-dup.png"))}


def test_shortcut_classifier_exposes_the_confound(confounded):
    _, _, meta = confounded
    single = dr.single_feature_auc(meta)
    assert single.iloc[0]["auc"] > 0.95                       # format or EXIF alone separates the labels
    for grouped in (True, False):
        cv = dr.cross_validate_shortcut(meta, grouped=grouped)
        assert cv["auc_mean"] > 0.95 and cv["recall_at_5pct_fpr_mean"] > 0.9, cv


def test_grouped_folds_keep_each_generator_in_one_fold(confounded):
    from sklearn.model_selection import StratifiedGroupKFold

    _, _, meta = confounded
    groups, y = dr.fold_groups(meta), meta["label"].to_numpy()
    for train, test in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(meta, y, groups):
        ai_train = set(meta.iloc[train].query("label == 1")["generator"])
        ai_test = set(meta.iloc[test].query("label == 1")["generator"])
        assert not ai_train & ai_test


def test_shortcut_cv_needs_two_generators(confounded):
    _, _, meta = confounded
    one_gen = meta[(meta["label"] == 0) | (meta["generator"] == "genA")].reset_index(drop=True)
    assert "error" in dr.cross_validate_shortcut(one_gen, grouped=True)


def _predictions(meta, path):
    rows = []
    for r in meta.itertuples():
        score = 0.9 if r.label == 1 else 0.1
        if r.file.endswith("real-001.jpg"):
            score = 0.99                                              # a confident false alarm
        rows.append({**{c: "" for c in bm.PRED_COLUMNS}, "model": "probe", "benchmark": r.benchmark,
                     "file": r.file, "label": r.label, "generator": r.generator, "format": r.format,
                     "score": score, "prediction": int(score >= 0.5), "score_mean": score, "score_max_all": score,
                     "error": ""})
    pd.DataFrame(rows, columns=bm.PRED_COLUMNS).to_csv(path, index=False)
    return path


def test_report_end_to_end(confounded, no_network):
    root, _, meta = confounded
    pred = _predictions(meta, root / "predictions.csv")
    out = root / "report"
    assert dr.main(["--root", str(root), "--out", str(out), "--predictions", str(pred), "--per-group", "6"]) == 0
    page = (out / "index.html").read_text()
    for section in ("Summary", "called AI", "At the upstream threshold 0.5", "Findings from this data", "What the images look like", "Shortcut test", "Near-duplicates",
                    "most confident mistakes", "Caveats", "Local only"):
        assert section in page
    assert "genC &lt;x&gt;" in page and "genC <x>" not in page         # names are escaped
    assert "File format:" in page and "data:image/jpeg;base64," in page
    assert "real-001.jpg" in page                                      # the false alarm is shown
    assert (out / "metadata.csv").exists() and (out / "near_duplicates.csv").exists()
    assert not no_network


def test_model_summary_counts_the_confusion_matrix():
    pred = pd.DataFrame({"model": "probe", "label": [0, 0, 0, 0, 1, 1, 1],
                         "score": [0.1, 0.2, 0.3, 0.7, 0.6, 0.8, 0.4], "error": ""})
    pred["prediction"] = (pred["score"] >= 0.5).astype(int)
    [s] = dr.model_summary(pred)
    assert s["at_default"] == {"tn": 3, "fp": 1, "fn": 1, "tp": 2}
    assert s["n_real"] == 4 and s["n_ai"] == 3
    assert s["auc"] == pytest.approx(10 / 12)                       # 10 of 12 (real, AI) pairs ordered
    lo, hi = s["auc_ci"]
    assert 0 <= lo <= s["auc"] <= hi <= 1
    assert s["at_5pct"]["fp"] == 0                                     # at most 5% of 4 reals: none flagged


def test_report_without_labels_fails_cleanly(tmp_path, capsys):
    assert dr.main(["--root", str(tmp_path), "--out", str(tmp_path / "r")]) == 1
    assert "labels.csv" in capsys.readouterr().err


def test_interrupted_metadata_run_resumes_from_the_checkpoint(confounded, monkeypatch):
    root, items, _ = confounded
    cache = root / "partial.csv"
    real_measure, calls = dr.image_metadata, {"n": 0}

    def dies_after_five(path):
        calls["n"] += 1
        if calls["n"] > 5:
            raise KeyboardInterrupt                         # stands in for a kill
        return real_measure(path)

    monkeypatch.setattr(dr, "image_metadata", dies_after_five)
    with pytest.raises(KeyboardInterrupt):
        dr.collect_metadata(items, root, cache, log=lambda *a: None, checkpoint_every=2)
    assert len(pd.read_csv(cache)) == 4                     # checkpoints at 2 and 4 measured images
    monkeypatch.setattr(dr, "image_metadata", lambda p: calls.__setitem__("n", calls["n"] + 1) or real_measure(p))
    calls["n"] = 0
    meta = dr.collect_metadata(items, root, cache, log=lambda *a: None, checkpoint_every=2)
    assert calls["n"] == len(items) - 4 and len(meta) == len(items)
    assert not cache.with_suffix(".csv.tmp").exists()
