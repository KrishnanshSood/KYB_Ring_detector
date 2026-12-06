from ringdetect.evaluate.er import pair_scores


def test_pair_scores_counts_pairs_from_contingency():
    # true entities: A has 3 records, B has 2. Prediction merges one B record into A.
    recs = [("A", "p1", "c1"), ("A", "p1", "c2"), ("A", "p1", "c3"),
            ("B", "p1", "c4"), ("B", "p2", "c5")]
    s = pair_scores(recs, cross_company_only=False)
    assert (s.true_pairs, s.predicted_pairs, s.correct_pairs) == (4, 6, 3)
    assert s.precision == 0.5 and s.recall == 0.75


def test_cross_company_only_drops_same_company_pairs():
    recs = [("A", "p1", "c1"), ("A", "p1", "c1"), ("A", "p1", "c2")]
    s = pair_scores(recs, cross_company_only=True)
    assert (s.true_pairs, s.predicted_pairs, s.correct_pairs) == (2, 2, 2)


def test_real_er_sample_is_blind_and_scores_labels(tmp_path):
    import csv

    from ringdetect.config import load_config
    from ringdetect.evaluate.er_real import LABEL_COLUMN, score_labels, write_sample
    from ringdetect.normalize.names import load_lexicon
    from ringdetect.synth.generator import generate

    cfg = load_config()
    synth = cfg.synth.model_copy(update={"n_companies": 1500, "n_rings": 4,
                                         "long_tail_rings": 0})
    ds, _ = generate(synth, 3, load_lexicon(cfg.paths.theme_lexicon))
    meta = write_sample(ds, 0.85, tmp_path, n=40, seed=1)
    assert sum(meta["sampled"].values()) == 40
    with open(tmp_path / "pairs_to_label.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    header = set(rows[0])
    assert LABEL_COLUMN in header and "a_name" in header and "b_name" in header
    assert not header & {"stratum", "model_merged", "pair_score", "reasons"}  # blind
    with open(tmp_path / "pairs_key.csv", encoding="utf-8") as fh:
        key = {r["pair_id"]: r for r in csv.DictReader(fh)}
    for r in rows:  # a labeller who agrees with the model on every pair
        r[LABEL_COLUMN] = "y" if key[r["pair_id"]]["model_merged"] == "1" else "n"
    with open(tmp_path / "pairs_to_label.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    r = score_labels(tmp_path, draws=2000)
    assert r["labelled"] == 40 and r["precision"] == 1.0
    assert r["recall_within_strata"] == 1.0
    lo, hi = r["precision_interval_95"]
    assert 0.8 < lo < hi <= 1.0                      # a perfect sample still has a width
    for v in r["per_stratum"].values():
        if v["interval_95"]:
            assert 0.0 <= v["interval_95"][0] <= v["interval_95"][1] <= 1.0
    assert score_labels(tmp_path, draws=2000) == r   # fixed seed: reproducible


def test_score_is_weighted_by_stratum_size(tmp_path):
    import csv
    import json

    import pytest

    from ringdetect.evaluate.er_real import LABEL_COLUMN, score_labels

    sizes = {"confident_merge": 1552, "borderline_merge": 97, "near_miss": 139}
    plan = [("confident_merge", 35, 35), ("borderline_merge", 30, 24), ("near_miss", 35, 7)]
    key, lab, i = [], [], 0
    for stratum, n, same in plan:
        for j in range(n):
            i += 1
            key.append({"pair_id": f"P{i:03d}", "stratum": stratum})
            lab.append({"pair_id": f"P{i:03d}", LABEL_COLUMN: "y" if j < same else "n"})
    for name, rows in (("pairs_key.csv", key), ("pairs_to_label.csv", lab)):
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (tmp_path / "sample_meta.json").write_text(json.dumps({"stratum_sizes": sizes}))
    r = score_labels(tmp_path, draws=4000)
    tp = 1552 * 1.0 + 97 * 0.8
    assert r["precision"] == pytest.approx(tp / (1552 + 97))
    assert r["recall_within_strata"] == pytest.approx(tp / (tp + 139 * 0.2))
    lo, hi = r["recall_interval_95"]
    assert lo < r["recall_within_strata"] < hi
    assert r["per_stratum"]["borderline_merge"]["same_person_rate"] == pytest.approx(0.8)
