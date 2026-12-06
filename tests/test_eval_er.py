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
    r = score_labels(tmp_path)
    assert r["labelled"] == 40 and r["precision"] == 1.0
    assert r["recall_within_strata"] == 1.0
