# similarity-join-blocking

Blocking for fuzzy record linkage: cut the quadratic pair space with a cheap key, then compare only
inside buckets. The demo measures what the cut costs in recall, which is the part people forget.

## Layout

```
blocking/join.py        token_key, prefix_key, candidate_pairs, jaccard, evaluate
tests/test_join.py      7 tests: key stability, pair uniqueness, recall loss, reduction
demo.py                the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
750 records, 150 planted duplicate pairs (one character changed)

blocking key     all pairs  candidates  reduction  block recall   recall  precision
surname_key         280875       27808      0.901         1.000    1.000      1.000  (76 ms)
token_key           280875       25200      0.910         0.873    0.873      1.000  (76 ms)
prefix_key          280875       18823      0.933         0.000    0.000      0.000  (51 ms)

the pair a prefix key loses: the typo changes the first characters
  original:  'khaled farouk giza ref00000' -> prefix key 'khal'
  duplicate: 'khaxed farouk giza ref00000' -> prefix key 'khax'
  surname key: 'faro' vs 'faro'
  jaccard similarity: 0.600

cost of comparing every pair instead of blocking, on the same data
  all pairs: 280875 comparisons in 0.65 s
  blocked:   27808 comparisons in 0.08 s (8x faster)
```

`python -m pytest -q`:

```
7 passed in 0.01s
```

## What the numbers say

- On 750 records with 150 planted duplicates (one character changed in the first name), blocking on
  the surname compares 27,808 pairs instead of 280,875: a 90 percent reduction, with full recall and
  full precision at a Jaccard threshold of 0.6.
- Keying on the alphabetically first token also reduces by 91 percent but loses recall: 0.873,
  because when the mistyped name is the one the key is built from, the duplicate lands in another
  bucket and is never compared.
- A prefix key is the worst of the three: 93 percent reduction and zero recall, since the typo is in
  the first characters it keys on.
- The comparison cost follows: 0.65 s for all pairs against 0.08 s blocked, 8x faster, on data where
  the fuzzy comparison itself is cheap.

## Limits

- One blocking key at a time. Real systems use several keys and union the candidate pairs, which
  recovers most of the lost recall at a higher pair count.
- Jaccard on tokens is the only similarity here. No phonetic keys, no TF-IDF weighting, no learned
  blocking, no clustering of matched pairs into entities.
- The truth set is planted, so recall is measured against known duplicates rather than against a
  human-labelled sample.
- Bucket sizes are unbounded: one very common key turns into an all-pairs comparison for that bucket.
