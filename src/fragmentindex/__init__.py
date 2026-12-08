"""Literal fragment index for the request firewall (initial implementation).

Fragments that never showed up in an allowed request are kept, ordered by
length so that the most specific ones occupy the limited number of slots.
Ordering by length is a simple way to prefer narrow rules, and the fragment
tally is stored next to each entry for auditing.
"""

MAGIC = b"FI2"
MIN_FRAGMENT = 5
MAX_FRAGMENT = 12
FRAGMENT_LIMIT = 120


def fragments(text):
    out = set()
    for width in range(MIN_FRAGMENT, MAX_FRAGMENT + 1):
        for start in range(len(text) - width + 1):
            out.add(text[start:start + width])
    return out


def fit(samples):
    counts = {}
    for item in samples:
        text = str(item["text"])
        blocked = int(item["blocked"])
        for piece in fragments(text):
            slot = counts.setdefault(piece, [0, 0])
            slot[blocked] += 1
    kept = [(piece, slot[1]) for piece, slot in counts.items()
            if slot[0] == 0 and slot[1] >= 2]
    kept.sort(key=lambda entry: (-len(entry[0]), entry[0]))
    return {"fragments": kept[:FRAGMENT_LIMIT]}


def score(model, queries):
    kept = model.get("fragments", [])
    out = []
    for raw in queries:
        text = str(raw)
        out.append(1 if any(piece in text for piece, _ in kept) else 0)
    return out


def serialize(model):
    blob = "\n".join("%s\t%d" % (piece, count) for piece, count in model.get("fragments", []))
    return MAGIC + blob.encode("utf-8")


def deserialize(data):
    fragments = []
    for line in data[3:].decode("utf-8").split("\n"):
        if not line:
            continue
        piece, _, count = line.partition("\t")
        fragments.append((piece, int(count)))
    return {"fragments": fragments}
