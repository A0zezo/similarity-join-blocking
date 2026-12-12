"""Blocking keys trade pair count for recall; measure both."""
import random
import time

from blocking import candidate_pairs, evaluate, jaccard, prefix_key, token_key


def surname_key(text):
    """Block on the surname: the usual choice when the first name is what gets mistyped."""
    parts = text.split()
    return parts[1][:4].lower() if len(parts) > 1 else ""

FIRST = "ahmed mohamed sara hassan layla omar nour khaled mariam youssef".split()
LAST = "abdallah elaziz hassan ibrahim kamel mostafa salah farouk zaki mahmoud".split()
CITY = "cairo alexandria giza luxor aswan tanta".split()


def make_records(n=600, seed=0):
    rnd = random.Random(seed)
    combos = [(f, l, c) for f in FIRST for l in LAST for c in CITY]
    rnd.shuffle(combos)
    # the trailing reference is unique per record, so only the planted duplicates are near-identical
    return [{"name": f"{f} {l} {c} ref{i:05d}"} for i, (f, l, c) in enumerate(combos[:n])]


def add_typo(record):
    """Duplicate a record with one character changed in the first word."""
    words = record["name"].split()
    first = words[0]                     # the id token at the end is untouched
    if len(first) > 2:
        i = len(first) // 2
        first = first[:i] + ("x" if first[i] != "x" else "y") + first[i + 1:]
    words[0] = first
    return {"name": " ".join(words)}


records = make_records()
duplicates = [add_typo(records[i]) for i in range(0, 300, 2)]
all_records = records + duplicates
truth = {(i, len(records) + k) for k, i in enumerate(range(0, 300, 2))}

print(f"{len(all_records)} records, {len(truth)} planted duplicate pairs (one character changed)")
print()
print(f"{'blocking key':<14}{'all pairs':>12}{'candidates':>12}{'reduction':>11}"
      f"{'block recall':>14}{'recall':>9}{'precision':>11}")
for name, key_fn in (("surname_key", surname_key), ("token_key", token_key),
                     ("prefix_key", prefix_key)):
    t0 = time.perf_counter()
    out = evaluate(all_records, truth, key_fn, threshold=0.6)
    elapsed = time.perf_counter() - t0
    print(f"{name:<14}{out['all_pairs']:>12}{out['candidate_pairs']:>12}"
          f"{out['reduction']:>11.3f}{out['blocking_recall']:>14.3f}"
          f"{out['recall']:>9.3f}{out['precision']:>11.3f}  ({elapsed * 1000:.0f} ms)")

print()
print("the pair a prefix key loses: the typo changes the first characters")
record = records[0]
duplicate = add_typo(record)
print(f"  original:  {record['name']!r} -> prefix key {prefix_key(record['name'])!r}")
print(f"  duplicate: {duplicate['name']!r} -> prefix key {prefix_key(duplicate['name'])!r}")
print(f"  surname key: {surname_key(record['name'])!r} vs {surname_key(duplicate['name'])!r}")
print(f"  jaccard similarity: {jaccard(record['name'], duplicate['name']):.3f}")

print()
print("cost of comparing every pair instead of blocking, on the same data")
n = len(all_records)
t0 = time.perf_counter()
checked = 0
for i in range(n):
    for j in range(i + 1, n):
        jaccard(all_records[i]["name"], all_records[j]["name"])
        checked += 1
full = time.perf_counter() - t0
t0 = time.perf_counter()
pairs = candidate_pairs(all_records, surname_key)
for i, j in pairs:
    jaccard(all_records[i]["name"], all_records[j]["name"])
blocked = time.perf_counter() - t0
print(f"  all pairs: {checked} comparisons in {full:.2f} s")
print(f"  blocked:   {len(pairs)} comparisons in {blocked:.2f} s ({full / blocked:.0f}x faster)")
