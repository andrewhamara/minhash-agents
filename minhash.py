"""MinHash signatures and LSH banding over word 3-shingles.

MinHash: for a set S and a random hash h, Pr[min h(A) == min h(B)] = J(A, B).
With 128 independent hashes, the fraction of matching signature slots is an
unbiased estimate of the Jaccard similarity (std. error <= 0.5/sqrt(128) ~ 0.044).

LSH: split the 128-slot signature into `bands` bands of `rows` slots. Two items
become candidates when any band matches exactly, which happens with probability
1 - (1 - J^rows)^bands -- an S-curve with its knee near (1/bands)^(1/rows).
Only candidates are compared, so lookup cost does not grow with the index.

Stdlib only; hashlib provides the base shingle hash, the MinHash logic is ours.
"""

import hashlib
import random
import re

NUM_PERM = 128
SHINGLE_K = 3
SEED = 580
MERSENNE_61 = (1 << 61) - 1          # prime modulus for the universal hash family
MAX_HASH = (1 << 61) - 1             # signature value of an empty set

_TOKEN = re.compile(r"[a-z0-9]+")
_HEXISH = re.compile(r"^[0-9a-f]+$")
_DIGITS = re.compile(r"\d+")


def tokens(text, mask_numbers=False):
    """Lower-case alphanumeric words. With mask_numbers, digit runs and hex ids become "0"."""
    toks = _TOKEN.findall(str(text).lower())
    if mask_numbers:
        toks = ["0" if _HEXISH.match(t) and any(c.isdigit() for c in t) else _DIGITS.sub("0", t)
                for t in toks]
    return toks


def shingles(text, k=SHINGLE_K, mask_numbers=False):
    """The set of word k-shingles; a text shorter than k words is one shingle."""
    toks = tokens(text, mask_numbers)
    if len(toks) < k:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def jaccard(a, b):
    """Exact Jaccard similarity of two sets (used only to check the estimator)."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class MinHasher:
    """128 hash functions h_i(x) = (a_i * x + b_i) mod p over a 64-bit shingle hash."""

    def __init__(self, num_perm=NUM_PERM, seed=SEED):
        rng = random.Random(seed)
        self.num_perm = num_perm
        self.params = [(rng.randrange(1, MERSENNE_61), rng.randrange(0, MERSENNE_61))
                       for _ in range(num_perm)]

    @staticmethod
    def _base_hash(shingle):
        return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")

    def signature(self, shingle_set):
        """Tuple of num_perm minimum hash values; an empty set gives all MAX_HASH."""
        if not shingle_set:
            return (MAX_HASH,) * self.num_perm
        xs = [self._base_hash(s) for s in shingle_set]
        p = MERSENNE_61
        return tuple(min((a * x + b) % p for x in xs) for a, b in self.params)

    def signature_of(self, text, mask_numbers=False):
        return self.signature(shingles(text, mask_numbers=mask_numbers))


def estimate_jaccard(sig_a, sig_b):
    """Fraction of signature slots that agree: the MinHash estimate of J."""
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


class LSH:
    """Banded LSH: bands * rows must equal the signature length."""

    def __init__(self, bands=32, rows=4):
        self.bands, self.rows = bands, rows
        self.buckets = [dict() for _ in range(bands)]

    def _band_keys(self, sig):
        assert len(sig) == self.bands * self.rows, "signature length != bands * rows"
        for b in range(self.bands):
            yield b, sig[b * self.rows:(b + 1) * self.rows]

    def insert(self, key, sig):
        for b, band in self._band_keys(sig):
            self.buckets[b].setdefault(band, []).append(key)

    def query(self, sig):
        """Keys sharing at least one identical band with `sig` (in insertion order)."""
        found = {}
        for b, band in self._band_keys(sig):
            for key in self.buckets[b].get(band, ()):
                found[key] = True
        return list(found)


class MinHashIndex:
    """Signatures + LSH + payloads: add texts, then query for estimated near-duplicates."""

    def __init__(self, mask_numbers=False, bands=32, rows=4, hasher=None):
        self.hasher = hasher or MinHasher()
        self.mask_numbers = mask_numbers
        self.lsh = LSH(bands, rows)
        self.sigs, self.payloads = {}, {}

    def signature(self, text):
        return self.hasher.signature_of(text, self.mask_numbers)

    def add(self, key, text, payload=None, sig=None):
        sig = sig or self.signature(text)
        self.sigs[key] = sig
        self.payloads[key] = payload
        self.lsh.insert(key, sig)
        return sig

    def similarity(self, key, sig):
        return estimate_jaccard(self.sigs[key], sig)

    def query(self, text=None, sig=None, extra_keys=()):
        """[(key, estimated J, payload)] for LSH candidates (plus extra_keys), best first."""
        sig = sig or self.signature(text)
        keys = dict.fromkeys(self.lsh.query(sig))
        keys.update(dict.fromkeys(k for k in extra_keys if k in self.sigs))
        hits = [(k, estimate_jaccard(self.sigs[k], sig), self.payloads[k]) for k in keys]
        return sorted(hits, key=lambda h: -h[1])
