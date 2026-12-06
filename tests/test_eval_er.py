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
