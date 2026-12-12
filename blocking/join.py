"""Blocking for fuzzy record linkage: cut the pair space before comparing anything.

All-pairs comparison is quadratic. Blocking puts records into buckets by a cheap key
and only compares within a bucket, so the work depends on bucket sizes rather than on
the size of the dataset. The cost is recall: a true pair whose records land in
different buckets is never seen.
"""
from __future__ import annotations

import re
from collections import defaultdict


def _tokens(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("record fields must be strings")
    return re.findall(r"[a-z0-9]+", text.lower())


def token_key(text: str, prefix_length: int = 4) -> str:
    """Key on the alphabetically first token, truncated: tolerant of word order."""
    toks = _tokens(text)
    if not toks:
        return ""
    return min(toks)[:prefix_length]


def prefix_key(text: str, length: int = 4) -> str:
    """Key on the first characters of the normalised string: cheap, brittle to typos."""
    normalised = "".join(_tokens(text))
    return normalised[:length]


def candidate_pairs(records, key_fn, field: str = "name"):
    """Return the set of index pairs that share a blocking key."""
    buckets = defaultdict(list)
    for index, record in enumerate(records):
        key = key_fn(record[field])
        if key:
            buckets[key].append(index)
    pairs = set()
    for members in buckets.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.add((members[i], members[j]))
    return pairs


def jaccard(a: str, b: str) -> float:
    left, right = set(_tokens(a)), set(_tokens(b))
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def evaluate(records, true_pairs, key_fn, field: str = "name", threshold: float = 0.5):
    """Compare the blocked join with an exhaustive one."""
    pairs = candidate_pairs(records, key_fn, field)
    n = len(records)
    all_pairs = n * (n - 1) // 2
    found = {pair for pair in true_pairs if pair in pairs}
    matches = {pair for pair in pairs if jaccard(records[pair[0]][field], records[pair[1]][field]) >= threshold}
    true_found = {pair for pair in true_pairs if pair in matches}
    return {
        "records": n,
        "all_pairs": all_pairs,
        "candidate_pairs": len(pairs),
        "reduction": 1 - len(pairs) / all_pairs if all_pairs else 0.0,
        "blocking_recall": len(found) / len(true_pairs) if true_pairs else 1.0,
        "matched_pairs": len(matches),
        "precision": len(true_found) / len(matches) if matches else 0.0,
        "recall": len(true_found) / len(true_pairs) if true_pairs else 1.0,
    }
