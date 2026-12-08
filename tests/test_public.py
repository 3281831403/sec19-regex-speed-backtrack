"""Firewall literal fragment index: verdict quality against index bytes.

Every case builds the model, serializes it, restores it from those bytes and
only then scores the queries, so both objectives are measured on the shipped
snapshot and never on in-process state.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fragmentindex as mod

QUALITY_MIN = 0.88
SIZE_MAX = 620


RULES = (
    "/admin/", "/.git/", "/wp-login", "/cgi-bin/", "etc/passwd",
    "/actuator/", "script>", "union select", "//evil", "/debug/",
    "/shell.php", "cgi-bin/php",
)
SEGMENTS = ("api", "v1", "v2", "users", "orders", "items", "static", "img",
            "login", "search", "docs", "assets", "media", "profile", "feed")


def make_workload(seed=1, samples=120, queries=80, rules=4, positives=0.5,
                  noise=0.0, empty=False):
    rnd = random.Random(seed)
    chosen = list(RULES[:rules])

    def path():
        depth = rnd.randint(1, 3)
        parts = [rnd.choice(SEGMENTS) for _ in range(depth)]
        text = "/" + "/".join(parts)
        if rnd.random() < 0.4:
            text += "/%d" % rnd.randrange(100)
        return text

    def sample():
        hit = rnd.random() < positives
        rule = rnd.choice(chosen)
        text = path()
        if hit:
            text = text + rule if rnd.random() < 0.5 else "/" + rule.strip("/") + text
        label = 1 if hit else 0
        if noise and rnd.random() < noise:
            label = 1 - label
        return {"text": text, "blocked": label}

    rows = [] if empty else [sample() for _ in range(samples)]
    lines = []
    truth = []
    for _ in range(queries):
        hit = rnd.random() < positives
        rule = rnd.choice(chosen)
        text = path()
        if hit:
            text = text + rule if rnd.random() < 0.5 else "/" + rule.strip("/") + text
        lines.append(text)
        truth.append(1 if hit else 0)
    return {"samples": rows, "queries": lines, "truth": truth}


def quality_of(preds, truth):
    tp = sum(1 for pred, want in zip(preds, truth) if pred and want)
    tn = sum(1 for pred, want in zip(preds, truth) if not pred and not want)
    fp = sum(1 for pred, want in zip(preds, truth) if pred and not want)
    fn = sum(1 for pred, want in zip(preds, truth) if not pred and want)
    tpr = tp / float(tp + fn) if tp + fn else 1.0
    tnr = tn / float(tn + fp) if tn + fp else 1.0
    return 0.5 * (tpr + tnr)


CASES = [
    dict(seed=301, rules=4, positives=0.5),
    dict(seed=302, rules=6, positives=0.35, samples=160),
    dict(seed=303, rules=3, positives=0.5, samples=90, noise=0.03),
    dict(seed=304, rules=8, positives=0.65, samples=200, queries=60),
    dict(seed=305, rules=5, positives=0.5, samples=60, queries=40),
]


def check_preds(preds, workload):
    for pred in preds:
        assert pred in (0, 1)


def measure(**options):
    workload = make_workload(**options)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(**options):
    quality, size = measure(**options)
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)


def accepted(quality, size):
    return quality >= QUALITY_MIN and size <= SIZE_MAX


def test_baseline_verdicts():
    assert_balanced(**CASES[0])


def test_rare_blocked_traffic():
    assert_balanced(**CASES[1])


def test_noisy_labels():
    assert_balanced(**CASES[2])


def test_wide_rule_set():
    assert_balanced(**CASES[3])


def test_roundtrip_is_deterministic():
    workload = make_workload(**CASES[4])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    assert data == mod.serialize(mod.fit(workload["samples"]))
    restored = mod.deserialize(data)
    assert mod.score(restored, workload["queries"]) == mod.score(model, workload["queries"])
    quality = quality_of(mod.score(restored, workload["queries"]), workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(data) <= SIZE_MAX
