"""Cluster-level metrics, the PR curve, pooling over seeds, and the report writers."""

import json

from ringdetect.config import load_config
from ringdetect.evaluate.metrics import classify, combine, evaluate, pr_curve
from ringdetect.models import Cluster
from ringdetect.report.figures import write_figures
from ringdetect.report.markdown import load_results, write_synthetic_eval
from ringdetect.synth.labels import Labels, RingLabel


def cl(cid, members, score):
    return Cluster(cluster_id=cid, company_numbers=members, score=score)


def labels():
    return Labels(seed=1, rings=[
        RingLabel(ring_id="R1", difficulty="easy", features=[], company_numbers=list("abcd")),
        RingLabel(ring_id="R2", difficulty="hard", features=[],
                  company_numbers=[f"l{i}" for i in range(20)]),
        RingLabel(ring_id="R3", difficulty="medium", features=[], company_numbers=list("pqr")),
    ], benign_groups=[["g1", "g2", "g3", "g4"]])


def test_classify_types_every_flagged_cluster():
    clusters = [
        cl("found", list("abc") + ["x"], 6.0),             # 3/4 of R1, 3/4 of the cluster
        cl("dup", ["a", "b", "d"], 5.0),                    # R1 again
        cl("frag", ["l1", "l2", "l3", "y"], 4.0),           # inside R2, covers 3 of 20
        cl("group", ["g1", "g2", "g3", "z"], 3.0),
        cl("other", ["u", "v", "w"], 2.6),
        cl("below", list("pqr"), 1.0),                      # under the threshold: ignored
    ]
    kinds = {o.cluster_id: o.kind for o in classify(clusters, labels(), 2.5)}
    assert kinds == {"found": "ring", "dup": "duplicate", "frag": "ring_fragment",
                     "group": "benign_group", "other": "other"}
    m = evaluate(clusters, labels(), 2.5)
    assert (m.true_positives, m.flagged, m.rings) == (1, 5, 3)
    assert m.precision == 0.2 and abs(m.recall - 1 / 3) < 1e-9
    assert m.recall_by_difficulty == {"easy": [1, 1], "hard": [0, 1], "medium": [0, 1]}
    assert m.false_positives == {"benign_group": 1, "ring_fragment": 1, "duplicate": 1,
                                 "other": 1}


def test_pr_curve_and_micro_average():
    clusters = [cl("a", list("abcd"), 6.0), cl("p", list("pqr"), 3.0), cl("o", ["u", "v"], 2.0)]
    curve = pr_curve(clusters, labels(), [1.0, 2.5, 5.0, 7.0])
    assert [p["flagged"] for p in curve] == [3, 2, 1, 0]
    assert [p["true_positives"] for p in curve] == [2, 2, 1, 0]
    assert curve[-1]["precision"] == 1.0 and curve[-1]["recall"] == 0.0
    # Pooled counts, not an average of ratios.
    m1 = evaluate(clusters, labels(), 2.5)                  # 2 of 2 flagged, 2 of 3 rings
    m2 = evaluate([cl("o", ["u", "v", "w"], 3.0)], labels(), 2.5)  # 0 of 1, 0 of 3
    pooled = combine([m1, m2])
    assert pooled.precision == 2 / 3 and pooled.recall == 2 / 6
    assert pooled.false_positives["other"] == 1


def _fake_result(preset):
    point = {"threshold": 2.5, "precision": 0.9, "recall": 0.8, "f1": 0.85, "flagged": 9,
             "true_positives": 8, "rings": 10}
    overall = {"threshold": 2.5, "flagged": 9, "true_positives": 8, "rings": 10,
               "precision": 0.9, "recall": 0.8, "f1": 0.85,
               "recall_by_difficulty": {"easy": [4, 4], "medium": [3, 3], "hard": [1, 3]},
               "false_positives": {"benign_group": 1, "ring_fragment": 0, "duplicate": 0,
                                   "other": 0},
               "company_precision": 0.9, "company_recall": 0.8, "company_f1": 0.85}
    worse = {**overall, "f1": 0.7, "precision": 0.8, "recall": 0.6, "true_positives": 6,
             "flagged": 8}
    return {"preset": preset, "seeds": [301], "companies_per_pool": 1000, "pool_days": 4,
            "threshold": 2.5, "overall": overall, "per_seed": [overall],
            "pr_curve": [{**point, "threshold": 1.0}, point, {**point, "threshold": 4.0}],
            "benign_only": {"seed": 401, "companies": 1000, "flagged_clusters": 1,
                            "flagged_companies": 4, "by_type": {"benign_group": 1}},
            "examples": [{"kind": "medium", "score": 5.0, "size": 4, "names": ["A LTD"],
                          "evidence": [{"signal": "shared_officers", "score": 1.0,
                                        "weight": 2.0, "contribution": 2.0,
                                        "messages": ["X is director of 4 of 4 companies"]}]}],
            "missed_rings": [{"seed": 301, "difficulty": "hard", "size": 5,
                              "features": ["name_theme", "birth_pattern"],
                              "best_cluster_overlap": 2, "best_cluster_size": 9,
                              "best_cluster_score": 0.7}],
            "false_positive_detail": [{"seed": 301, "kind": "other", "size": 4, "score": 2.6,
                                       "signals": {"shared_officers": 2.0,
                                                   "sic_homogeneity": 0.3}}],
            "ablation": {"shared_officers": worse, "theme_blocks (candidates)": overall}}


def test_report_and_figures(tmp_path):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    for preset in ("realistic", "default"):
        (eval_dir / f"{preset}.json").write_text(json.dumps(_fake_result(preset)))
    results = load_results(eval_dir)
    assert list(results) == ["default", "realistic"]
    figures = write_figures(results, tmp_path / "figures")
    assert set(figures) == {"pr_curve", "recall_by_difficulty", "ablation"}
    assert all(p.stat().st_size > 1000 for p in figures.values())
    md = write_synthetic_eval(results, load_config(), tmp_path / "synthetic_eval.md", figures)
    text = md.read_text(encoding="utf-8")
    for needle in ("| default |", "piece of a ring",
                   "2.5 (used)", "no difference on these pools", "Missed rings",
                   "name_theme, birth_pattern", "shared officers +2.00", "-0.15",
                   "figures/pr_curve.png",
                   "Worked example", "301"):
        assert needle in text, needle
    assert "—" not in text and "–" not in text      # no em or en dashes


def test_saved_results_are_deterministic_and_carry_no_timings():
    from ringdetect.evaluate.runner import run_preset

    cfg = load_config()
    cfg.synth = cfg.synth.model_copy(update={"n_companies": 800, "n_rings": 3,
                                             "benign_groups": 2, "long_tail_rings": 0})
    runs = [json.dumps(run_preset(cfg, "default", seeds=[7], ablation=False, log=lambda m: None),
                       sort_keys=True) for _ in range(2)]
    assert runs[0] == runs[1]

    def keys(x):
        if isinstance(x, dict):
            for k, v in x.items():
                yield k
                yield from keys(v)
        elif isinstance(x, list):
            for v in x:
                yield from keys(v)

    assert not [k for k in keys(json.loads(runs[0]))
                if any(w in k for w in ("second", "time", "elapsed"))]


def test_report_shows_before_and_after(tmp_path):
    eval_dir = tmp_path / "eval"
    (eval_dir / "previous").mkdir(parents=True)
    new = _fake_result("default")
    old = {**_fake_result("default"), "label": "milestone 5 detector"}
    old["overall"] = {**old["overall"], "true_positives": 6, "recall": 0.6}
    (eval_dir / "default.json").write_text(json.dumps(new))
    (eval_dir / "previous" / "default.json").write_text(json.dumps(old))
    results = load_results(eval_dir)
    md = write_synthetic_eval(results, load_config(), tmp_path / "synthetic_eval.md", {})
    text = md.read_text(encoding="utf-8")
    assert "milestone 5 detector" in text
    assert "| default | rings found | 6/10 | 8/10 |" in text
