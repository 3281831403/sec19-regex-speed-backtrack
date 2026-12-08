"""Literal fragment index for the request firewall.

The index is rebuilt from the labeled sample stream on every ``fit`` call, so
it tracks the operational rule set: signatures that stop appearing in blocked
traffic are simply never re-mined (a removed rule shrinks the table on the
next rebuild), while a newly added rule is recovered from its own samples.

Mining model
------------
In this traffic each blocked request contains one injected rule as a literal
contiguous span, whereas allowed requests only use the small benign path
vocabulary.  The miner therefore:

1. learns the benign path vocabulary from pure-alphabetic slash-components
   that recur at interior positions (injected rules are welded onto the head
   or tail, so boundary rule words never clear the frequency floor);
2. enumerates bounded substrings (windows) of every sample and counts
   document frequencies separately on blocked and allowed samples; windows
   explainable by the benign vocabulary are dropped;
3. keeps fragments with solid blocked support that are essentially absent
   from allowed traffic.  A tiny amount of allowed contamination is tolerated
   when blocked support is strong -- that is the label-noise regime of the
   noisy acceptance case (a flipped attack sample lands in the allowed bucket);
4. runs a deterministic greedy set cover over the blocked documents under
   the 620-byte snapshot budget.  Each step takes the fragment covering the
   most still-uncovered blocked samples; ties prefer cleaner (fewer allowed
   hits), then boundary-anchored spans (they stay valid across both insertion
   placements and carry no random neighbouring context), then the longest
   invariant span, then lexicographic order.  On well-sampled rule clusters
   the winner is the rule signature itself, so the table holds one compact
   fragment per active rule rather than long context windows.

The snapshot is a deterministic length-framed binary table (``MAGIC`` followed
by ``[1-byte UTF-8 length][bytes]`` records).  Acceptance scores the restored
snapshot, and the framing round-trips every fragment exactly (spaces,
``>``, dots and slashes included).
"""

import re

MAGIC = b"FI2"

# Acceptance contract (see tests/test_public.py and tools/bench.py).
QUALITY_MIN = 0.88
SIZE_MAX = 620

# Fragment window widths.  The lower bound keeps short accidental trigrams
# out; the upper bound comfortably covers every shipped rule signature.
MIN_FRAGMENT_LEN = 4
MAX_FRAGMENT_LEN = 24

# A fragment must be seen in at least this many blocked samples.  The smallest
# official workload still gives every active rule ~5 blocked samples.
MIN_BLOCKED_SUPPORT = 2

# Label-noise tolerance: a signature contaminated by a couple of flipped
# attack samples (wrongly labeled allowed) is kept when its blocked support
# is strong and dominates the contamination.  Genuine benign pieces have
# allowed/blocked frequencies of the same order and never pass this gate.
NOISE_ALLOWED_HITS = 2
MIN_NOISE_BLOCKED_SUPPORT = 6
NOISE_SUPPORT_RATIO = 3

# Each record costs one length byte plus the UTF-8 payload.
LENGTH_PREFIX_BYTES = 1
MAX_RECORD_PAYLOAD = 255

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ALPHA_WORD_RE = re.compile(r"^[a-z]+$")
# Anything outside the benign path alphabet (letters/digits/slash) is a
# strong attack marker: '.', '-', '>', space, ...
_MARKER_RE = re.compile(r"[^a-z0-9/]")


def _windows(text):
    """All bounded-length substrings of ``text`` (duplicates possible)."""
    n = len(text)
    upper = min(MAX_FRAGMENT_LEN, n)
    for width in range(MIN_FRAGMENT_LEN, upper + 1):
        for start in range(n - width + 1):
            yield text[start:start + width]


def _row_text(item):
    if isinstance(item, dict):
        return str(item.get("text", ""))
    return str(item)


def _row_blocked(item):
    if isinstance(item, dict):
        return int(item.get("blocked", 0))
    return 0


def _entry_fragment(entry):
    """Normalize a stored table entry to a plain fragment string."""
    if isinstance(entry, (tuple, list)):
        return str(entry[0])
    return str(entry)


def _slash_components(text):
    return [part for part in text.split("/") if part]


def _build_benign_vocabulary(texts):
    """Pure-alphabetic path components recurring at an interior position.

    Injected rules are welded onto the head or tail of a request, so a plain
    word recurring in an interior slash-component across at least two samples
    is certainly part of the benign path vocabulary (the segment words).
    Boundary rule words such as ``admin`` never clear this floor, and a fused
    weld product (``assetsetc``) reaches an interior position at most once.
    """
    interior_df = {}
    for text in texts:
        components = _slash_components(text)
        for component in set(components[1:-1]):
            if _ALPHA_WORD_RE.match(component):
                interior_df[component] = interior_df.get(component, 0) + 1
    return {word for word, df in interior_df.items() if df >= 2}


def _is_benign_token(token, benign_words):
    if not _ALPHA_WORD_RE.match(token):
        # Digit runs and mixed tokens ("v1", "42") never establish benignity.
        return False
    if token in benign_words:
        return True
    # A window may truncate a benign word at either edge ("ers" of "orders",
    # "logi" of "login"); such truncations are benign evidence too.
    return any(word.startswith(token) or word.endswith(token)
               for word in benign_words)


def _eligible_fragment(frag, benign_words):
    """Whether a window may serve as a blocking signature.

    Marker-bearing fragments always qualify.  Otherwise the fragment is
    rejected when every alphanumeric token it contains is explained by the
    benign path vocabulary (this keeps ``login`` out while ``wp-login`` stays
    via its hyphen marker / unknown ``wp`` token).
    """
    if _MARKER_RE.search(frag):
        return True
    tokens = _TOKEN_RE.findall(frag)
    if not tokens:
        return False
    return not all(_is_benign_token(tok, benign_words) for tok in tokens)


def _boundary_pieces(text):
    """Rule-shaped spans anchored at the head or tail of ``text``.

    Injected rules are concatenated at a request boundary.  A rule may itself
    contain slashes (``/etc/passwd/...``), so every slash-bounded prefix and
    its leading-slash-free variant are offered; the final slash-delimited
    tail component is added as well.  The contrast and eligibility gates
    discard any benign spans this produces.  Boundary pieces are preferred
    during selection because they stay valid across both insertion placements
    and do not glue on a random neighbouring path token (e.g. the ``2`` in
    ``.../2/actuator/``).
    """
    out = set()
    n = len(text)
    if n < MIN_FRAGMENT_LEN:
        return out
    for i, ch in enumerate(text):
        if ch == "/" and i >= MIN_FRAGMENT_LEN:
            out.add(text[:i])
            if i + 1 >= MIN_FRAGMENT_LEN:
                out.add(text[1:i])
    last = text.rfind("/", 0, n - 1)
    if last >= 0 and n - last - 1 >= MIN_FRAGMENT_LEN:
        out.add(text[last + 1:])
    return out


def fit(samples):
    """Build the fragment model from labeled ``{"text", "blocked"}`` rows.

    Returns a model dict ``{"fragments": [str, ...]}`` safe for
    :func:`serialize` and :func:`score`.  Fully deterministic: equal sample
    streams produce byte-identical snapshots.
    """
    rows = list(samples or ())
    blocked = []
    allowed = []
    texts = []
    for item in rows:
        text = _row_text(item)
        texts.append(text)
        if _row_blocked(item) == 1:
            blocked.append(text)
        else:
            allowed.append(text)

    if not blocked:
        return {"fragments": []}

    benign_words = _build_benign_vocabulary(texts)

    # Document frequency of every bounded window observed in allowed traffic.
    # A fragment that is itself a benign path piece shows up here.
    allowed_df = {}
    for text in allowed:
        for frag in set(_windows(text)):
            allowed_df[frag] = allowed_df.get(frag, 0) + 1

    # Blocked document sets per fragment: document frequency (a fragment
    # counts once per sample even if it occurs several times in that text).
    blocked_docs = {}
    boundary_set = set()
    for index, text in enumerate(blocked):
        for piece in _boundary_pieces(text):
            if _eligible_fragment(piece, benign_words):
                boundary_set.add(piece)
        for frag in set(_windows(text)):
            if not _eligible_fragment(frag, benign_words):
                continue
            docs = blocked_docs.get(frag)
            if docs is None:
                blocked_docs[frag] = {index}
            else:
                docs.add(index)

    candidates = []
    for frag in sorted(blocked_docs):
        docs = blocked_docs[frag]
        blocked_support = len(docs)
        if blocked_support < MIN_BLOCKED_SUPPORT:
            continue
        allowed_hits = allowed_df.get(frag, 0)
        if allowed_hits > 0 and not (
                allowed_hits <= NOISE_ALLOWED_HITS
                and blocked_support >= MIN_NOISE_BLOCKED_SUPPORT
                and blocked_support >= NOISE_SUPPORT_RATIO * allowed_hits):
            # Shared with genuine allowed traffic (e.g. the benign segment
            # "login" inside the rule "wp-login"), weakly evidenced, or
            # contaminated beyond the label-noise tail: never a blocker.
            continue
        candidates.append((frag, frozenset(docs), blocked_support, allowed_hits))

    budget = SIZE_MAX - len(MAGIC)
    chosen = []
    used_bytes = 0
    covered = set()
    total_docs = set(range(len(blocked)))

    while True:
        best_key = None
        best = None  # (fragment, framed cost, covered-document set)
        for frag, docs, _b, allowed_hits in candidates:
            cost = LENGTH_PREFIX_BYTES + len(frag.encode("utf-8"))
            if used_bytes + cost > budget:
                continue
            gain = len(docs - covered)
            if gain <= 0:
                continue
            # Max coverage first; then zero/near-zero allowed contamination;
            # then boundary-anchored spans; then the longest invariant span;
            # lexicographic tie-break makes the choice deterministic.
            key = (-gain, allowed_hits,
                   0 if frag in boundary_set else 1, -len(frag), frag)
            if best_key is None or key < best_key:
                best_key = key
                best = (frag, cost, docs)
        if best is None:
            break
        frag, cost, docs = best
        chosen.append(frag)
        used_bytes += cost
        covered.update(docs)
        if covered.issuperset(total_docs):
            break

    # Order is irrelevant to scoring (OR containment) but a canonical sorted
    # order makes snapshots and repeated fits byte-identical.
    chosen.sort()
    return {"fragments": chosen}


def serialize(model):
    """Encode the model as the compact, deterministic FI2 snapshot bytes."""
    out = bytearray(MAGIC)
    entries = model.get("fragments", ()) if isinstance(model, dict) else ()
    for entry in entries:
        payload = _entry_fragment(entry).encode("utf-8")
        if len(payload) > MAX_RECORD_PAYLOAD:
            raise ValueError("fragment too long for FI2 snapshot record")
        out.append(len(payload))
        out.extend(payload)
    if len(out) > SIZE_MAX:
        raise ValueError("fragment snapshot is %d bytes, limit %d"
                         % (len(out), SIZE_MAX))
    return bytes(out)


def deserialize(data):
    """Restore a model from :func:`serialize` bytes."""
    if not data or bytes(data[:len(MAGIC)]) != MAGIC:
        raise ValueError("bad FI2 fragment index snapshot")
    fragments = []
    i = len(MAGIC)
    n = len(data)
    while i < n:
        length = data[i]
        i += LENGTH_PREFIX_BYTES
        if i + length > n:
            raise ValueError("truncated FI2 fragment index snapshot")
        fragments.append(data[i:i + length].decode("utf-8"))
        i += length
    return {"fragments": fragments}


def score(model, queries):
    """Return one verdict (1 block / 0 allow) per query, in order."""
    if isinstance(model, dict):
        entries = model.get("fragments", [])
    else:
        entries = model or []
    needles = [_entry_fragment(entry) for entry in entries]
    verdicts = []
    for raw in queries:
        text = str(raw)
        verdicts.append(1 if any(frag in text for frag in needles) else 0)
    return verdicts
