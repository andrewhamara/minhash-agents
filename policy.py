"""Task-level reuse: answer an incoming task from a verified earlier one, or decline.

MinHash says how similar two requests read; it cannot say whether they are the same
item. A hard negative (same story, other platform; same memo, other status) can be
0.9 similar and still have a different answer. The policy therefore stacks three tests,
and reuses only when all pass:

  1. Retrieval   -- LSH candidates over word 3-shingles of the request text, plus every
                    indexed record with the same validation key ("key blocking", so a
                    paraphrase of a key-identical item is still looked at).
  2. Validation  -- the record's normalised key fields (the visible rule each dataset's
                    INSTRUCTIONS.md states) must equal the task's. Necessary, not sufficient.
  3. Similarity  -- estimated Jaccard >= tau. Tau is calibrated per dataset from
                    history.jsonl alone: among history pairs that share a key but carry
                    *different* verified answers (observable hard negatives), the most
                    similar one sets the bar, plus a margin. No evidence -> a conservative
                    floor. Nothing in hidden/ is read.

If two validated candidates above tau disagree on the answer, the policy declines.
Agent answers enter the index only after the verifier passed (record_verified).
"""

import itertools
import json
import os
import re
import time
from dataclasses import dataclass, field

from minhash import MinHashIndex

ID_RE = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b")
STATUS_STEMS = [("approved", ("approv", "authoris")), ("rejected", ("reject", "declin")),
                ("request", ("request", "pending")), ("resolved", ("resolv", "closed")),
                ("open", ("ongoing", "under investigation")), ("final", ("effective", "in force")),
                ("draft", ("draft", "for comment"))]


# --- normalisers (the rules printed in each dataset's INSTRUCTIONS.md) ------------------
def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def norm_code(code):
    return re.sub(r"[^a-z0-9]", "", str(code or "").lower())


def norm_frame(frame):
    frame = re.sub(r"\.py::", ".", str(frame).strip().lower())
    return re.sub(r":\d+$", "", frame.replace("/", ".").replace("::", "."))


def norm_series(version):
    m = re.search(r"(\d+)\.(\d+)", str(version))
    return "%s.%s" % m.groups() if m else norm(version)


def status_class(text):
    text = norm(text)
    return next((cls for cls, stems in STATUS_STEMS if any(s in text for s in stems)), None)


def norm_author(name):
    name = str(name).strip()
    surname, given = ([p.strip() for p in name.split(",", 1)] if "," in name
                      else (name.split()[-1], " ".join(name.split()[:-1])) if " " in name else (name, ""))
    return norm(surname), norm(given)[:1]


def norm_doi(doi):
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/|^doi:\s*", "", str(doi or "").strip().lower())
    return doi.rstrip(". ")


# --- schemas: what is the key, the text and the answer of a record ----------------------
@dataclass
class Schema:
    name: str
    key: callable       # record -> hashable validation key
    text: callable      # record -> text that is shingled
    answer: callable    # history record -> its verified answer object


SCHEMAS = [
    Schema("tickets",
           key=lambda r: (norm(r["product"]), norm_code(r["error_code"]), norm(r["platform"])),
           text=lambda r: "%s\n%s" % (r["subject"], r["body"]),
           answer=lambda r: {"resolution_id": r["resolution_id"]}),
    Schema("bugs",
           key=lambda r: (str(r["exception"]).split(".")[-1].lower(), norm_frame(r["top_frame"]),
                          norm_series(r["version"])),
           text=lambda r: "%s\n%s\n%s" % (r["title"], r["body"], r.get("stacktrace", "")),
           answer=lambda r: {"component": r["component"], "root_cause": r["root_cause"]}),
    Schema("citations",
           key=lambda r: (norm_doi(r["citation"].get("doi")), norm(r["citation"].get("title")),
                          tuple(norm_author(a) for a in r["citation"].get("authors", [])),
                          norm(r["citation"].get("venue")), str(r["citation"].get("year"))),
           text=lambda r: r["raw"],
           answer=lambda r: r["verdict"]),
    Schema("corpus",
           key=lambda r: (norm_code(r["scenario"]), norm(r["kind"]), norm_code(r["target"])),
           text=lambda r: "%s\n%s" % (r["subject"], r["body"]),
           answer=lambda r: r["answer"]),
    Schema("docs",   # last: detected by title + body alone
           key=lambda r: ((ID_RE.search(r["title"].upper()) or [None])[0],
                          status_class(r["title"] + " " + r["body"])),
           text=lambda r: "%s\n%s" % (r["title"], r["body"]),
           answer=lambda r: {"category": r["category"], "duplicate_of": r["hid"]}),
]
DETECT = {"tickets": "error_code", "bugs": "top_frame", "citations": "citation", "corpus": "scenario",
          "docs": "title"}


def schema_for(record):
    return next(s for s in SCHEMAS if DETECT[s.name] in record)


# --- the policy -------------------------------------------------------------------------
@dataclass
class Decision:
    reuse: bool
    answer: dict = None
    match: str = None          # id of the reused record
    similarity: float = 0.0    # estimated Jaccard of the best validated candidate
    tau: float = 0.0
    reason: str = ""
    seconds: float = 0.0       # lookup overhead
    candidates: list = field(default_factory=list)   # (id, est J, key matches) for the log


class ReusePolicy:
    def __init__(self, history, tau=None, margin=0.1, floor=0.3, cap=0.9, validate=True):
        self.schema = schema_for(history[0]) if history else None   # else taken from the first task
        self.index = MinHashIndex()
        self.by_key = {}           # validation key -> [record ids]
        self.validate = validate   # False only for the "MinHash alone" ablation
        for rec in history:
            self._add(rec["hid"], rec, self.schema.answer(rec))
        self.calibration = self._calibrate(history)
        self.tau = tau if tau is not None else min(cap, max(floor, self.calibration["max_conflict"] + margin))

    @classmethod
    def from_env(cls, env_dir, **kw):
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as fh:
            return cls([json.loads(line) for line in fh if line.strip()], **kw)

    def _add(self, rid, record, answer):
        key = self.schema.key(record)
        self.index.add(rid, self.schema.text(record), {"key": key, "answer": answer})
        self.by_key.setdefault(key, []).append(rid)

    def _calibrate(self, history):
        """Most similar pair of history records with the same key but different answers."""
        groups = {}
        for rec in history:
            groups.setdefault(self.schema.key(rec), []).append(rec["hid"])
        conflicts = []
        for ids in groups.values():
            for a, b in itertools.combinations(ids, 2):
                pa, pb = self.index.payloads[a], self.index.payloads[b]
                if _comparable(pa["answer"]) != _comparable(pb["answer"]):
                    conflicts.append((self.index.similarity(a, self.index.sigs[b]), a, b))
        top = max(conflicts, default=(0.0, None, None))
        return {"pairs_same_key": sum(len(g) * (len(g) - 1) // 2 for g in groups.values()),
                "conflicts": len(conflicts), "max_conflict": top[0], "max_conflict_pair": top[1:]}

    def lookup(self, task):
        start = time.perf_counter()
        try:
            key, text = self.schema.key(task), self.schema.text(task)
        except (AttributeError, KeyError, TypeError):   # no schema yet, or fields the key needs are missing
            key, text = None, ""
        if not text.strip():
            return Decision(False, tau=self.tau, reason="task has no usable key or text",
                            seconds=time.perf_counter() - start)
        hits = self.index.query(text, extra_keys=self.by_key.get(key, ()))
        cands = [(rid, j, p["key"] == key) for rid, j, p in hits]
        valid = [(rid, j, p) for rid, j, p in hits if p["key"] == key or not self.validate]
        above = [(rid, j, p) for rid, j, p in valid if j >= self.tau]
        d = Decision(False, tau=self.tau, candidates=cands[:5])
        if valid:
            d.match, d.similarity = valid[0][0], valid[0][1]
        if not hits:
            d.reason = "no candidate"
        elif not valid:
            d.reason = "candidates fail key validation"
        elif not above:
            d.reason = "best validated J %.2f < tau %.2f" % (valid[0][1], self.tau)
        elif len({_comparable(p["answer"]) for _, _, p in above}) > 1:
            d.reason = "validated candidates disagree"
        else:
            d.reuse, d.answer, d.reason = True, dict(above[0][2]["answer"]), "reuse"
        d.seconds = time.perf_counter() - start
        return d

    def record_verified(self, task, answer):
        """Index an agent answer; call only after the verifier passed it."""
        self.schema = self.schema or schema_for(task)
        self._add(task["tid"], task, dict(answer))


def _comparable(answer):
    """Answers compared on meaning: docs' duplicate_of names the record itself, so drop it."""
    return json.dumps({k: v for k, v in answer.items() if k != "duplicate_of"}, sort_keys=True).lower()
