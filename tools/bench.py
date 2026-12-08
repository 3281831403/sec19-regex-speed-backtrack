"""Benchmark for the request firewall fragment index."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fragmentindex as mod

QUALITY_MIN = 0.88
SIZE_MAX = 620

RULES = (
    "/admin/", "/.git/", "/wp-login", "/cgi-bin/", "etc/passwd",
    "/actuator/", "/debug/", "/shell.php", "/backup/", "/.env",
    "/console/", "/jmx/",
)
SEGMENTS = ("api", "v1", "v2", "users", "orders", "items", "static", "img",
            "login", "search", "docs", "assets", "media", "profile", "feed")


def build(scale):
    if scale == "small":
        seed, samples, queries, rules, positives = 931, 70, 50, 3, 0.5
    else:
        seed, samples, queries, rules, positives = 932, 160, 70, 6, 0.45
    rnd = random.Random(seed)
    chosen = list(RULES[:rules])

    def path():
        parts = [rnd.choice(SEGMENTS) for _ in range(rnd.randint(1, 3))]
        text = "/" + "/".join(parts)
        if rnd.random() < 0.4:
            text += "/%d" % rnd.randrange(100)
        return text

    def place(text, rule):
        return text + rule if rnd.random() < 0.5 else "/" + rule.strip("/") + text

    rows = []
    for _ in range(samples):
        hit = rnd.random() < positives
        rule = rnd.choice(chosen)
        text = path()
        if hit:
            text = place(text, rule)
        rows.append({"text": text, "blocked": 1 if hit else 0})
    asked = []
    truth = []
    for _ in range(queries):
        hit = rnd.random() < positives
        rule = rnd.choice(chosen)
        text = path()
        if hit:
            text = place(text, rule)
        asked.append(text)
        truth.append(1 if hit else 0)
    return rows, asked, truth


def quality_of(preds, truth):
    tp = sum(1 for pred, want in zip(preds, truth) if pred and want)
    tn = sum(1 for pred, want in zip(preds, truth) if not pred and not want)
    fp = sum(1 for pred, want in zip(preds, truth) if pred and not want)
    fn = sum(1 for pred, want in zip(preds, truth) if not pred and want)
    tpr = tp / float(tp + fn) if tp + fn else 1.0
    tnr = tn / float(tn + fp) if tn + fp else 1.0
    return 0.5 * (tpr + tnr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    for scale in scales:
        samples, queries, truth = build(scale)
        model = mod.fit(samples)
        data = mod.serialize(model)
        restored = mod.deserialize(data)
        preds = mod.score(restored, queries)
        quality = quality_of(preds, truth)
        status = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
        print("scale=%-5s samples=%-4d queries=%-3d quality=%.4f size=%d "
              "quality_min=%.2f size_max=%d -> %s"
              % (scale, len(samples), len(queries), quality, len(data),
                 QUALITY_MIN, SIZE_MAX, status))


if __name__ == "__main__":
    main()
