"""Drop one signal at a time (and the theme-block candidates) and measure F1.

Each variant reruns candidate selection and scoring on the same pool context, so
the only thing that changes is the dropped component. The flag threshold is held
fixed, which is how the detector would be used.
"""

from __future__ import annotations

from ringdetect.config import SIGNALS, Config
from ringdetect.detect.pipeline import run_detection
from ringdetect.evaluate.metrics import Metrics, evaluate
from ringdetect.features.graph import PoolContext
from ringdetect.models import Dataset
from ringdetect.normalize.names import ThemeIndex
from ringdetect.synth.labels import Labels

NO_THEME_BLOCKS = "theme_blocks (candidates)"


def ablate(ds: Dataset, labels: Labels, cfg: Config, index: ThemeIndex, ctx: PoolContext
           ) -> dict[str, Metrics]:
    threshold = cfg.thresholds.flag_score
    out: dict[str, Metrics] = {}
    for signal in SIGNALS:
        res = run_detection(ds, cfg, index, disabled=frozenset({signal}), context=ctx)
        out[signal] = evaluate(res.clusters, labels, threshold)
    no_blocks = cfg.model_copy(deep=True)
    no_blocks.thresholds.theme_blocks = False
    res = run_detection(ds, no_blocks, index, context=ctx)
    out[NO_THEME_BLOCKS] = evaluate(res.clusters, labels, threshold)
    return out
