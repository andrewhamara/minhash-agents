"""Run the four configurations on the datasets and log one JSON row per task.

    python run.py --datasets tickets,configs --configs baseline,task,content,both --limit 3

Per (config, dataset) the incoming tasks run in `seq` order, so a task can reuse the
verified answer of an earlier one. Different (config, dataset) jobs run in parallel.
Per task: [task-level lookup] -> agent in a fresh working directory [with content-level
tool wrappers] -> verify.py -> [index the answer if it passed]. Results go to
results/raw/<config>__<dataset>.jsonl; finished tasks are skipped on a rerun.

Nothing in external/ is modified: the harness is driven through its public Harness
arguments (model, extra_tools, on_event), and grading goes through each verify.py.
"""

import argparse
import concurrent.futures as cf
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
SPARTACUS = os.path.join(ROOT, "external", "Spartacus")
BENCH = os.path.join(ROOT, "external", "Assignment2_COMP_580")
DATASETS_DIR = os.path.join(BENCH, "assignment2", "datasets")
sys.path[:0] = [SPARTACUS, BENCH]

from spartacus import Harness, provider  # noqa: E402

from content import ContentReuse  # noqa: E402
from policy import ReusePolicy  # noqa: E402

MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 40
PROMPT = ("Solve the request in task.json by following INSTRUCTIONS.md in this directory. "
          "Write the answer to answer.json exactly as the instructions specify.")
DATASETS = ["tickets", "bugs", "docs", "hosts", "configs", "code", "threads", "logs"]
CONFIGS = {"baseline": (False, False), "task": (True, False), "content": (False, True), "both": (True, True)}


def load_tasks(dataset, datasets_dir=DATASETS_DIR):
    inc = os.path.join(datasets_dir, dataset, "env", "incoming")
    tasks = [json.load(open(os.path.join(inc, f), encoding="utf-8")) for f in sorted(os.listdir(inc))]
    return sorted(tasks, key=lambda t: t["seq"])


def load_verifier(dataset, datasets_dir=DATASETS_DIR):
    """The dataset's verify.py; a regenerated set without one borrows the bundled verifier and its own labels."""
    path = os.path.join(datasets_dir, dataset, "verify.py")
    if not os.path.exists(path):
        path = os.path.join(DATASETS_DIR, dataset, "verify.py")
    spec = importlib.util.spec_from_file_location("verify_" + dataset, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HIDDEN = os.path.join(datasets_dir, dataset, "hidden")   # grade against this set's labels
    return module


def passed(verifier, tid, answer):
    checks = verifier.grade(tid, answer)
    return all(ok for ok, _ in checks.values()), [k for k, (ok, _) in checks.items() if not ok]


def make_workdir(dataset, task, workdir, datasets_dir=DATASETS_DIR):
    """INSTRUCTIONS.md, history.jsonl (and any other reference file), task.json, the task's scenario."""
    env = os.path.join(datasets_dir, dataset, "env")
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    for name in os.listdir(env):
        if name in ("incoming", "scenarios"):
            continue
        src = os.path.join(env, name)
        (shutil.copytree if os.path.isdir(src) else shutil.copy)(src, os.path.join(workdir, name))
    with open(os.path.join(workdir, "task.json"), "w", encoding="utf-8") as fh:
        json.dump(task, fh, indent=2)
    if "scenario" in task:   # corpus dataset: copy the scenario's files (CFG1000 -> scenarios/CFG-1000/)
        scen_root = os.path.join(env, "scenarios")
        want = re.sub(r"[^a-z0-9]", "", task["scenario"].lower())
        match = [d for d in os.listdir(scen_root) if re.sub(r"[^a-z0-9]", "", d.lower()) == want]
        if match:
            shutil.copytree(os.path.join(scen_root, match[0]), workdir, dirs_exist_ok=True)


def read_answer(workdir):
    try:
        with open(os.path.join(workdir, "answer.json"), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def run_agent(workdir, use_content, model, max_turns):
    """One Spartacus run; returns counters, content-layer stats and any error."""
    counts = {"requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}

    def on_event(kind, payload):
        if kind == "assistant":
            counts["requests"] += 1
            usage = payload.get("usage") or {}
            counts["input_tokens"] += usage.get("input", 0)
            counts["output_tokens"] += usage.get("output", 0)
        elif kind == "tool_start":
            counts["tool_calls"] += 1

    reuse = ContentReuse(workdir) if use_content else None
    agent = Harness(workdir, model=model, on_event=on_event, persist=False, max_turns=max_turns,
                    extra_tools=reuse.tools() if reuse else None)
    error = None
    try:
        agent.run(PROMPT)
    except Exception as exc:   # an API failure is a failed task, not a crashed experiment
        error = "%s: %s" % (type(exc).__name__, exc)
    with open(os.path.join(workdir, "transcript.json"), "w", encoding="utf-8") as fh:
        json.dump(agent.messages, fh, indent=1, default=str)
    return counts, (reuse.stats if reuse else []), error


def run_job(dataset, config, args):
    """All tasks of one dataset under one configuration, sequentially, resumable."""
    use_task, use_content = CONFIGS[config]
    out_path = os.path.join(args.out, "raw", "%s__%s.jsonl" % (config, dataset))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {}
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            row = json.loads(line)
            if not row["error"]:   # API failures are retried on a rerun; the last row per tid counts
                done[row["tid"]] = row
    root = args.data_root
    verifier = load_verifier(dataset, root)
    policy = ReusePolicy.from_env(os.path.join(root, dataset, "env"), tau=args.tau) if use_task else None
    tasks = load_tasks(dataset, root)[:args.limit] if args.limit else load_tasks(dataset, root)
    for task in tasks:
        tid = task["tid"]
        if tid in done:   # resume: rebuild the index exactly as the first run did
            row = done[tid]
            if policy and row["passed"] and not row["reused"]:
                policy.record_verified(task, row["answer"])
            continue
        row = {"dataset": dataset, "config": config, "tid": tid, "seq": task["seq"], "model": args.model,
               "reused": False, "requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
               "lookup_s": 0.0, "content_s": 0.0, "error": None}
        start = time.perf_counter()
        decision = policy.lookup(task) if policy else None
        if decision:
            row.update(lookup_s=decision.seconds, tau=decision.tau, match=decision.match,
                       similarity=round(decision.similarity, 4), reason=decision.reason,
                       candidates=[(c[0], round(c[1], 3), c[2]) for c in decision.candidates])
        if decision and decision.reuse:
            row["reused"], answer = True, decision.answer
        else:
            workdir = os.path.join(args.runs, config, dataset, tid)
            make_workdir(dataset, task, workdir, root)
            counts, stats, row["error"] = run_agent(workdir, use_content, args.model, args.max_turns)
            row.update(counts)
            answer = read_answer(workdir)
            if stats:
                row.update(content_s=sum(s["seconds"] for s in stats),
                           content_calls=len(stats), content_folds=sum(s["folded"] for s in stats),
                           content_chars_in=sum(s["orig_chars"] for s in stats),
                           content_chars_out=sum(s["out_chars"] for s in stats))
        row["total_s"] = time.perf_counter() - start
        row["answer"] = answer
        row["passed"], row["failed_checks"] = passed(verifier, tid, answer)
        if policy and row["passed"] and not row["reused"]:
            policy.record_verified(task, answer)   # index only verified agent answers
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        print("%-8s %-8s %s %s reused=%s tools=%d in_tok=%d %.1fs%s" % (
            config, dataset, tid, "PASS" if row["passed"] else "FAIL", row["reused"], row["tool_calls"],
            row["input_tokens"], row["total_s"], "  ERR " + row["error"][:80] if row["error"] else ""),
            flush=True)
    return dataset, config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--limit", type=int, default=0, help="first N tasks (by seq) per dataset; 0 = all")
    ap.add_argument("--workers", type=int, default=8, help="(config, dataset) jobs run in parallel")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument("--tau", type=float, default=None, help="override the calibrated task threshold")
    ap.add_argument("--data-root", default=DATASETS_DIR,
                    help="folder holding <dataset>/env, verify.py and hidden/ (e.g. regenerated or held-out sets)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--runs", default=os.path.join(tempfile.gettempdir(), "minhash-agents-runs"),
                    help="per-task working directories (outside the repo, away from the datasets' hidden/)")
    args = ap.parse_args(argv)
    try:
        provider.api_key("gemini")   # load the key file once, before threads race to load it lazily
    except RuntimeError as error:   # fine when every task is already done or answered by reuse
        print("warning: %s" % error, flush=True)
    # dataset-major: all configs of a dataset run together, so a partial run still compares them
    jobs = [(d, c) for d in args.datasets.split(",") for c in args.configs.split(",")]
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, d, c, args): (d, c) for d, c in jobs}
        for fut in cf.as_completed(futures):
            try:
                fut.result()
            except Exception:
                print("job %s failed:\n%s" % (futures[fut], traceback.format_exc()), flush=True)


if __name__ == "__main__":
    main()
