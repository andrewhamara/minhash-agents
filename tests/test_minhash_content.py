"""Unit tests: MinHash estimator accuracy, LSH recall, policy safety, lossless content folds."""

import glob
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "external", "Spartacus"), os.path.join(ROOT, "external", "Assignment2_COMP_580")]
DATA = os.path.join(ROOT, "external", "Assignment2_COMP_580", "assignment2", "datasets")

import minhash as mh  # noqa: E402
from content import ContentReuse, expand, strip_numbers  # noqa: E402
from policy import ReusePolicy  # noqa: E402


def _history_texts(dataset):
    with open(os.path.join(DATA, dataset, "env", "history.jsonl")) as fh:
        return [(r["subject"] if "subject" in r else r["title"]) + "\n" + r["body"] for r in map(json.loads, fh)]


def test_shingles_are_word_trigrams():
    assert mh.shingles("The quick brown fox") == {"the quick brown", "quick brown fox"}
    assert mh.shingles("E-1042 at 10:30", mask_numbers=True) == {"e 0 at", "0 at 0", "at 0 0"}


def test_signature_is_deterministic_and_128_long():
    a, b = mh.MinHasher(), mh.MinHasher()
    sig = a.signature_of("a b c d e f")
    assert len(sig) == 128 and sig == b.signature_of("a b c d e f")


def test_estimate_close_to_exact_jaccard():
    texts = _history_texts("tickets")
    hasher, rng = mh.MinHasher(), random.Random(0)
    errors = []
    for _ in range(300):
        x, y = rng.sample(texts, 2)
        exact = mh.jaccard(mh.shingles(x), mh.shingles(y))
        errors.append(abs(exact - mh.estimate_jaccard(hasher.signature_of(x), hasher.signature_of(y))))
    assert sum(errors) / len(errors) < 0.03 and max(errors) < 0.15


def test_lsh_retrieves_near_duplicates():
    texts = _history_texts("docs")
    index = mh.MinHashIndex()
    for i, t in enumerate(texts):
        index.add(i, t)
    for i, t in enumerate(texts[:30]):
        edited = t.replace(" the ", " a ", 2)
        assert index.query(edited)[0][0] == i


def test_policy_never_reuses_a_wrong_answer_from_history():
    """Replay each incoming stream against history only; every reuse must pass the verifier."""
    import importlib.util
    for dataset in ["tickets", "bugs", "docs", "configs", "logs"]:
        spec = importlib.util.spec_from_file_location("v", os.path.join(DATA, dataset, "verify.py"))
        verifier = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verifier)
        policy = ReusePolicy.from_env(os.path.join(DATA, dataset, "env"))
        for path in glob.glob(os.path.join(DATA, dataset, "env", "incoming", "*.json")):
            task = json.load(open(path))
            decision = policy.lookup(task)
            if decision.reuse:
                assert all(ok for ok, _ in verifier.grade(task["tid"], decision.answer).values()), task["tid"]


def test_folds_are_lossless_and_gated(tmp_path):
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    base = "\n".join("%s_%s_%d = %s %s  # setting for %s" % (words[i % 10], words[(i * 3) % 10], i,
                                                           words[(i * 7) % 10], i, words[(i // 10) % 10])
                      for i in range(60))
    lines = base.split("\n")
    lines[10] = "alpha_delta_10 = CHANGED 999"
    del lines[40]
    lines.insert(20, "new_key = 42")
    (tmp_path / "a.txt").write_text(base)
    (tmp_path / "b.txt").write_text("\n".join(lines))
    (tmp_path / "c.txt").write_text("\n".join("totally different line %d xyz" % (i * 7) for i in range(60)))
    reuse = ContentReuse(str(tmp_path))
    read = {t.name: t for t in reuse.tools()}["read_file"]
    full_a = read.run(path="a.txt")
    folded = read.run(path="b.txt")
    assert folded.startswith("[reuse]") and len(folded) < len(full_a) / 2
    assert "CHANGED 999" in folded and "new_key = 42" in folded and "- base 41:" in folded
    assert expand(base.split("\n"), folded) == lines
    assert not read.run(path="c.txt").startswith("[reuse]")          # dissimilar: original
    assert read.run(path="a.txt").startswith("[reuse] a.txt is identical")  # exact repeat


def test_folds_lossless_on_real_scenarios():
    for dataset in ["configs", "hosts", "code", "revisions"]:
        for sdir in sorted(glob.glob(os.path.join(DATA, dataset, "env", "scenarios", "*")))[:6]:
            reuse = ContentReuse(sdir)
            for path in sorted(glob.glob(os.path.join(sdir, "**", "*"), recursive=True)):
                if not os.path.isfile(path):
                    continue
                rel = os.path.relpath(path, sdir)
                original = reuse.core["read_file"].run(path=rel)
                out = reuse.fold(rel, original, numbered=True)
                stat = reuse.stats[-1]
                if stat["folded"] and " is identical to " not in out.split("\n")[0]:
                    assert expand(reuse.bases[stat["base"]], out) == strip_numbers(original)


def test_segment_folds_in_multi_file_bash_output_are_lossless():
    """`for f in ...; do echo "==> $f <=="; cat $f; done` prints many near-copies in one output."""
    import re
    from content import split_segments
    for dataset, cmd in [("configs", 'for f in config/*.yaml; do echo "=== $f"; cat $f; done'),
                         ("code", 'for f in adapters/*.py; do echo "--- $f"; cat $f; done')]:
        for sdir in sorted(glob.glob(os.path.join(DATA, dataset, "env", "scenarios", "*")))[:4]:
            reuse = ContentReuse(sdir)
            raw = reuse.core["bash"].run(command=cmd)
            out = {t.name: t for t in reuse.tools()}["bash"].run(command=cmd)
            assert len(out) < len(raw)
            raw_segs = {p: body for _, p, body in split_segments(raw.split("\n"), reuse._paths()) if p}
            for _, path, body in split_segments(out.split("\n"), reuse._paths()) or []:
                if body and body[0].startswith("[reuse] %s = " % path):
                    base = re.match(r"\[reuse\] \S+ = (\S+) ", body[0]).group(1)
                    assert expand(reuse.bases[base], "\n".join(body)) == raw_segs[path]


def _varied_file(n=60, changed=None):
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    lines = ["%s_%s_%d = %s %d  # setting for %s" % (words[i % 10], words[(i * 3) % 10], i, words[(i * 7) % 10], i,
                                                      words[(i // 10) % 10]) for i in range(n)]
    for i, text in (changed or {}).items():
        lines[i] = text
    return "\n".join(lines)


def test_truncated_bash_output_is_never_folded_or_used_as_a_base(tmp_path):
    reuse = ContentReuse(str(tmp_path))
    cut = _varied_file() + "\n... 4000 characters cut ...\n" + _varied_file()
    assert reuse.fold("output #1 of `cat big`", cut) == cut
    assert reuse.stats[-1]["reason"] == "truncated output" and not reuse.bases


def test_rereading_a_folded_file_shows_it_in_full(tmp_path):
    (tmp_path / "a.txt").write_text(_varied_file())
    (tmp_path / "b.txt").write_text(_varied_file(changed={10: "CHANGED = 1"}))
    read = {t.name: t for t in ContentReuse(str(tmp_path)).tools()}["read_file"]
    read.run(path="a.txt")
    assert read.run(path="b.txt").startswith("[reuse]")
    assert not read.run(path="b.txt").startswith("[reuse]")   # asked again: the full file


def test_bash_labels_are_unique_per_call(tmp_path):
    reuse = ContentReuse(str(tmp_path))
    bash = {t.name: t for t in reuse.tools()}["bash"]
    prefix = "echo " + "x" * 90
    bash.run(command=prefix + " && printf '%s' first")
    bash.run(command=prefix + " && printf '%s' second")
    labels = [s["label"] for s in reuse.stats]
    assert len(set(labels)) == len(labels)


def test_policy_declines_tasks_it_cannot_key_and_handles_empty_history():
    policy = ReusePolicy.from_env(os.path.join(DATA, "tickets", "env"))
    task = json.load(open(sorted(glob.glob(os.path.join(DATA, "tickets", "env", "incoming", "*.json")))[0]))
    task.pop("platform")
    assert not policy.lookup(task).reuse
    empty = ReusePolicy([])
    assert not empty.lookup(task).reuse


def test_verifier_for_a_regenerated_set_reads_that_sets_labels(tmp_path):
    import shutil
    import run
    shutil.copytree(os.path.join(DATA, "docs", "hidden"), tmp_path / "docs" / "hidden")
    verifier = run.load_verifier("docs", str(tmp_path))   # no verify.py in tmp_path/docs
    assert verifier.HIDDEN == str(tmp_path / "docs" / "hidden")


def test_only_the_segment_bash_cut_into_is_left_alone(tmp_path):
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_text(_varied_file())
    reuse = ContentReuse(str(tmp_path))
    out = "\n".join(["=== a.txt", _varied_file(), "=== b.txt", _varied_file(25), "... 900 characters cut ...",
                     _varied_file(), "=== c.txt", _varied_file()])
    folded = reuse.fold("output #1 of `dump`", out)
    assert "[reuse] c.txt is identical to a.txt" in folded       # the whole segment after the cut folds
    assert "... 900 characters cut ..." in folded and "b.txt" not in reuse.bases   # the cut one stays as is
