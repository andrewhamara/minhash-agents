"""Tables and figures for the report.

    python analyze.py            # summary tables + figures from results/raw/*.jsonl
    python analyze.py --offline  # threshold sweeps that need no model calls

Hidden labels are read here only through each dataset's verify.py (and, for the
content sweep, hidden/content.json as an evaluation-only check). The three
implementation modules never read hidden/.
"""

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import run  # noqa: F401  (puts the submodules on sys.path)
from content import ContentReuse, expand, strip_numbers
from policy import ReusePolicy
from run import DATASETS, DATASETS_DIR, ROOT, load_tasks, load_verifier, passed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
CONFIG_ORDER = ["baseline", "task", "content", "both"]
COLORS = {"baseline": "#257de0", "task": "#f47230", "content": "#00b894", "both": "#f2a600"}
CORPUS = ["hosts", "configs", "code", "threads", "logs"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)


# ---------------------------------------------------------------------------- results
def load_rows():
    rows = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "raw", "*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            rows[(r["config"], r["dataset"], r["tid"])] = r   # last row per task wins
    return list(rows.values())


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["config"])].append(r)
    out = []
    for (d, c), rs in groups.items():
        n = len(rs)
        reused = [r for r in rs if r["reused"]]
        cin = sum(r.get("content_chars_in", 0) for r in rs)
        out.append({
            "dataset": d, "config": c, "tasks": n,
            "accuracy": sum(r["passed"] for r in rs) / n,
            "reused": len(reused), "reuse_wrong": sum(not r["passed"] for r in reused),
            "tool_calls": sum(r["tool_calls"] for r in rs), "requests": sum(r["requests"] for r in rs),
            "input_tokens": sum(r["input_tokens"] for r in rs),
            "time_s": sum(r["total_s"] for r in rs),
            "lookup_s": sum(r["lookup_s"] for r in rs), "content_s": sum(r["content_s"] for r in rs),
            "content_folds": sum(r.get("content_folds", 0) for r in rs),
            "content_chars_saved": cin - sum(r.get("content_chars_out", 0) for r in rs),
            "errors": sum(bool(r["error"]) for r in rs)})
    order = {d: i for i, d in enumerate(DATASETS)}
    return sorted(out, key=lambda s: (order.get(s["dataset"], 99), CONFIG_ORDER.index(s["config"])))


def write_tables(summary):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    base = {s["dataset"]: s for s in summary if s["config"] == "baseline"}
    lines = ["| dataset | config | n | accuracy | reused (wrong) | tool calls | requests | input tokens | "
             "Δ tokens vs base | time (s) | MinHash overhead (s) |", "|" + "---|" * 11]
    for s in summary:
        b = base.get(s["dataset"])
        delta = "%+.0f%%" % (100 * (s["input_tokens"] / b["input_tokens"] - 1)) if b and b["input_tokens"] else "–"
        lines.append("| %s | %s | %d | %.1f%% | %d (%d) | %d | %d | %s | %s | %.0f | %.2f |" % (
            s["dataset"], s["config"], s["tasks"], 100 * s["accuracy"], s["reused"], s["reuse_wrong"],
            s["tool_calls"], s["requests"], format(s["input_tokens"], ","), delta, s["time_s"],
            s["lookup_s"] + s["content_s"]))
    totals = defaultdict(lambda: defaultdict(float))
    for s in summary:
        for k in ("tasks", "reused", "reuse_wrong", "tool_calls", "requests", "input_tokens", "time_s",
                  "lookup_s", "content_s"):
            totals[s["config"]][k] += s[k]
        totals[s["config"]]["passed"] += s["accuracy"] * s["tasks"]
    lines += ["", "| config | tasks | accuracy | reused (wrong) | tool calls | requests | input tokens | time (s) | "
              "MinHash overhead (s) |", "|" + "---|" * 9]
    for c in CONFIG_ORDER:
        t = totals.get(c)
        if t:
            lines.append("| %s | %d | %.1f%% | %d (%d) | %d | %d | %s | %.0f | %.2f |" % (
                c, t["tasks"], 100 * t["passed"] / t["tasks"], t["reused"], t["reuse_wrong"], t["tool_calls"],
                t["requests"], format(int(t["input_tokens"]), ","), t["time_s"], t["lookup_s"] + t["content_s"]))
    with open(os.path.join(RESULTS, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def write_latex_rows(summary):
    """Table rows for report/report.tex, read there with \\rows (like make_tables.py)."""
    out = os.path.join(ROOT, "report", "tables")
    os.makedirs(out, exist_ok=True)
    totals = defaultdict(lambda: defaultdict(float))
    for s in summary:
        t = totals[s["config"]]
        for k in ("tasks", "reused", "reuse_wrong", "tool_calls", "requests", "input_tokens", "time_s"):
            t[k] += s[k]
        t["passed"] += s["accuracy"] * s["tasks"]
    with open(os.path.join(out, "overall.tex"), "w") as fh:
        for c in CONFIG_ORDER:
            t = totals.get(c)
            if t:
                fh.write("%s & %.1f\\%% & %d (%d) & %s & %s & %.1fM & %s \\\\\n" % (
                    c, 100 * t["passed"] / t["tasks"], t["reused"], t["reuse_wrong"],
                    format(int(t["tool_calls"]), ","), format(int(t["requests"]), ","),
                    t["input_tokens"] / 1e6, format(int(t["time_s"]), ",")))
    with open(os.path.join(out, "datasets.tex"), "w") as fh:
        last = None
        for s in summary:
            if last and s["dataset"] != last:
                fh.write("\\addlinespace\n")
            fh.write("%s & %s & %.1f\\%% & %d (%d) & %d & %.2fM & %.2f \\\\\n" % (
                s["dataset"] if s["dataset"] != last else "", s["config"], 100 * s["accuracy"],
                s["reused"], s["reuse_wrong"], s["tool_calls"], s["input_tokens"] / 1e6,
                s["lookup_s"] + s["content_s"]))
            last = s["dataset"]


def extra_stats(rows):
    """Noise floor (same task, identical settings) and the token savings attributable to folds."""
    import statistics
    from spartacus import tools as sp_tools
    by = {(r["config"], r["dataset"], r["tid"]): r for r in rows}
    diffs, same, base = [], 0, 0
    for (c, d, t), r in by.items():
        if c == "task" and not r["reused"] and ("baseline", d, t) in by:
            b = by[("baseline", d, t)]["input_tokens"]
            diffs.append((r["input_tokens"] - b) / max(1, b))
            same, base = same + r["input_tokens"], base + b
    q = statistics.quantiles(diffs, n=4)
    out = {"noise_floor": {"tasks": len(diffs), "median": statistics.median(diffs), "q1": q[0], "q3": q[2],
                           "aggregate": same / base - 1}, "fold_savings": {}}
    for cfg in ("content", "both"):
        saved, total = defaultdict(int), defaultdict(int)
        for (c, d, t), r in by.items():
            if c == cfg:
                total[d] += r["input_tokens"]
        for tr in glob.glob(os.path.join(ROOT, "runs", cfg, "*", "*", "transcript.json")):
            d, wd = tr.split(os.sep)[-3], os.path.dirname(tr)
            msgs, core, calls = json.load(open(tr)), {t.name: t for t in sp_tools.core_tools(wd)}, []
            for i, m in enumerate(msgs):
                if m["role"] == "assistant":
                    calls += m.get("tool_calls") or []
                elif m["role"] == "tool":
                    call = calls.pop(0) if calls else None
                    if call and (m["text"].startswith("[reuse]") or "\n[reuse] " in m["text"]):
                        args = {k: v for k, v in call["args"].items() if k in ("path", "command", "timeout")}
                        orig = core[call["name"]].run(**args)   # re-run the tool: the original output
                        later = sum(1 for x in msgs[i + 1:] if x["role"] == "assistant")
                        saved[d] += max(0, len(orig) - len(m["text"])) // 4 * later
        out["fold_savings"][cfg] = {d: {"tokens_saved": saved[d], "share": saved[d] / (saved[d] + total[d])}
                                    for d in sorted(total)}
        tot_s, tot_t = sum(saved.values()), sum(total.values())
        out["fold_savings"][cfg]["all"] = {"tokens_saved": tot_s, "share": tot_s / (tot_s + tot_t)}
    json.dump(out, open(os.path.join(RESULTS, "extra_stats.json"), "w"), indent=1)
    nf = out["noise_floor"]
    print("noise floor: %d tasks, median %+.0f%%, IQR %+.0f%%..%+.0f%%, aggregate %+.1f%%" % (
        nf["tasks"], 100 * nf["median"], 100 * nf["q1"], 100 * nf["q3"], 100 * nf["aggregate"]))
    for cfg in ("content", "both"):
        print("fold savings %-7s %.1f%% of input tokens" % (cfg, 100 * out["fold_savings"][cfg]["all"]["share"]))


def plot_results(summary):
    os.makedirs(FIGS, exist_ok=True)
    by = {(s["dataset"], s["config"]): s for s in summary}
    datasets = [d for d in DATASETS if (d, "baseline") in by]
    configs = [c for c in CONFIG_ORDER if any((d, c) in by for d in datasets)]

    # 1. input tokens per dataset, grouped bars (one axis, one measure)
    fig, ax = plt.subplots(figsize=(10, 4))
    width = 0.8 / len(configs)
    for k, c in enumerate(configs):
        xs = [i + (k - (len(configs) - 1) / 2) * width for i in range(len(datasets))]
        ys = [by[(d, c)]["input_tokens"] / by[(d, c)]["tasks"] / 1000 if (d, c) in by else 0 for d in datasets]
        ax.bar(xs, ys, width * 0.9, color=COLORS[c], label=c)
    ax.set_xticks(range(len(datasets)), datasets)
    style(ax, "Mean input tokens per task", ylabel="thousand tokens")
    ax.legend(frameon=False, ncols=len(configs), loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "tokens_by_dataset.png"), dpi=200)

    # 2. efficiency vs correctness: token change vs accuracy change, relative to baseline
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c in [c for c in configs if c != "baseline"]:
        pts = [(100 * (by[(d, c)]["input_tokens"] / by[(d, "baseline")]["input_tokens"] - 1),
                100 * (by[(d, c)]["accuracy"] - by[(d, "baseline")]["accuracy"]), d)
               for d in datasets if (d, c) in by and by[(d, "baseline")]["input_tokens"]]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=40, color=COLORS[c], label=c,
                   edgecolors="white", linewidths=1.5, zorder=3)
        if c == "both":
            for k, (x, y, d) in enumerate(sorted(pts)):
                ax.annotate(d, (x, y), xytext=(0, 9 if k % 2 == 0 else -13), textcoords="offset points",
                            fontsize=8, color=MUTED, ha="center")
    ax.axhline(0, color="#999999", linewidth=1)
    ax.axvline(0, color="#999999", linewidth=1)
    style(ax, "Efficiency vs correctness (each point = one dataset)",
          "input tokens vs baseline (%)", "accuracy vs baseline (points)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "efficiency_vs_accuracy.png"), dpi=200)

    # 3. overhead vs savings, per dataset, for the combined configuration
    if all((d, "both") in by for d in datasets):
        fig, ax = plt.subplots(figsize=(10, 4))
        saved = [(by[(d, "baseline")]["time_s"] - by[(d, "both")]["time_s"]) for d in datasets]
        over = [by[(d, "both")]["lookup_s"] + by[(d, "both")]["content_s"] for d in datasets]
        xs = range(len(datasets))
        ax.bar([x - 0.2 for x in xs], saved, 0.36, color=COLORS["both"], label="wall time saved vs baseline (s)")
        ax.bar([x + 0.2 for x in xs], over, 0.36, color=COLORS["baseline"], label="MinHash + diff overhead (s)")
        ax.set_xticks(list(xs), datasets)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(0, max(saved + over) * 4)
        style(ax, "Computational overhead vs time saved (both mechanisms)", ylabel="seconds (symlog)")
        ax.legend(frameon=False, loc="upper center", ncols=2, bbox_to_anchor=(0.5, -0.12))
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "overhead_vs_savings.png"), dpi=200)
    plt.close("all")


# ---------------------------------------------------------------------------- offline sweeps
TAUS = [round(0.05 * i, 2) for i in range(1, 20)]


def task_sweep(datasets):
    """Replay each stream through the policy for a grid of tau, with and without key validation.

    The index starts from history.jsonl and, when a baseline run exists, grows with the
    baseline agent's answers that passed verification (exactly what the live runner indexes).
    """
    rows = []
    for d in datasets:
        verifier, tasks = load_verifier(d), load_tasks(d)
        agent = {}
        path = os.path.join(RESULTS, "raw", "baseline__%s.jsonl" % d)
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                if r["passed"] and not r["error"]:
                    agent[r["tid"]] = r["answer"]
        env = os.path.join(DATASETS_DIR, d, "env")
        calibrated = ReusePolicy.from_env(env).tau
        for validate in (True, False):
            for tau, is_cal in [(t, False) for t in TAUS] + [(calibrated, True)]:
                pol = ReusePolicy.from_env(env, tau=tau, validate=validate)
                ok = bad = 0
                for t in tasks:
                    dec = pol.lookup(t)
                    if dec.reuse:
                        good = passed(verifier, t["tid"], dec.answer)[0]
                        ok, bad = ok + good, bad + (not good)
                    elif t["tid"] in agent:
                        pol.record_verified(t, agent[t["tid"]])
                rows.append({"dataset": d, "validate": validate, "tau": tau, "calibrated": is_cal,
                             "tasks": len(tasks), "reuse_ok": ok, "reuse_wrong": bad})
        print("task sweep %-8s calibrated tau=%.2f" % (d, calibrated), flush=True)
    return rows


def plot_task_sweep(rows, datasets):
    fig, axes = plt.subplots(2, (len(datasets) + 1) // 2, figsize=(13, 6), sharex=True, sharey=True)
    for ax, d in zip(axes.flat, datasets):
        for validate, ls in ((True, "-"), (False, "--")):
            rs = sorted([r for r in rows if r["dataset"] == d and r["validate"] == validate and not r["calibrated"]],
                        key=lambda r: r["tau"])
            tag = "key + MinHash" if validate else "MinHash only"
            ax.plot([r["tau"] for r in rs], [100 * r["reuse_ok"] / r["tasks"] for r in rs], ls, lw=2,
                    color=COLORS["task"], label="correct reuse (%s)" % tag)
            ax.plot([r["tau"] for r in rs], [100 * r["reuse_wrong"] / r["tasks"] for r in rs], ls, lw=2,
                    color=COLORS["baseline"], label="wrong reuse (%s)" % tag)
        cal = next(r for r in rows if r["dataset"] == d and r["validate"] and r["calibrated"])
        ax.axvline(cal["tau"], color="#999999", lw=1, ls=":")
        style(ax, "%s (calibrated τ=%.2f)" % (d, cal["tau"]))
    for ax in axes[-1]:
        ax.set_xlabel("similarity threshold τ", color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of incoming tasks", color=MUTED)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(FIGS, "task_threshold_sweep.png"), dpi=200)
    plt.close(fig)


def content_sweep(datasets, taus=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    """Read every file of every scenario in sorted order through the content layer."""
    rows = []
    for d in datasets:
        truth = json.load(open(os.path.join(DATASETS_DIR, d, "hidden", "content.json")))
        for tau in taus:
            orig = out = folds = calls = lossless = shown = answer_lines = 0
            for sdir in sorted(glob.glob(os.path.join(DATASETS_DIR, d, "env", "scenarios", "*"))):
                reuse = ContentReuse(sdir, tau=tau)
                lines_of = truth[os.path.basename(sdir)]["answer_lines"]
                for path in sorted(glob.glob(os.path.join(sdir, "**", "*"), recursive=True)):
                    if not os.path.isfile(path):
                        continue
                    rel = os.path.relpath(path, sdir)
                    full = reuse.core["read_file"].run(path=rel)
                    res = reuse.fold(rel, full, numbered=True)
                    st = reuse.stats[-1]
                    orig, out, calls = orig + len(full), out + len(res), calls + 1
                    if st["folded"]:
                        folds += 1
                        exact = " is identical to " in res.split("\n")[0]
                        lossless += exact or expand(reuse.bases[st["base"]], res) == strip_numbers(full)
                        for n in lines_of.get(rel, []):   # answer line in the diff, or inherited from the base
                            answer_lines += 1
                            shown += not exact and (("\n~ %d:" % n) in res or ("\n~ %d " % n) in res
                                                    or ("\n+ %d:" % n) in res)
            rows.append({"dataset": d, "tau": tau, "files": calls, "folds": folds, "lossless": lossless,
                         "chars_in": orig, "chars_out": out, "saved": 1 - out / orig,
                         "answer_lines_in_folds": answer_lines, "answer_lines_explicit": shown})
        print("content sweep %-8s done" % d, flush=True)
    return rows


def plot_content_sweep(rows, datasets):
    fig, ax = plt.subplots(figsize=(7, 4))
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for color, d in zip(palette, datasets):
        rs = sorted([r for r in rows if r["dataset"] == d], key=lambda r: r["tau"])
        ax.plot([r["tau"] for r in rs], [100 * r["saved"] for r in rs], "-o", lw=2, ms=4, color=color, label=d)
    style(ax, "Content folding: characters saved when reading every file once",
          "content similarity threshold τc", "% of characters saved")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "content_threshold_sweep.png"), dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="run the threshold sweeps (no model calls)")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    args = ap.parse_args(argv)
    datasets = args.datasets.split(",")
    os.makedirs(FIGS, exist_ok=True)
    if args.offline:
        rows = task_sweep(datasets)
        json.dump(rows, open(os.path.join(RESULTS, "task_sweep.json"), "w"), indent=1)
        plot_task_sweep(rows, datasets)
        corpus = [d for d in datasets if d in CORPUS]
        crow = content_sweep(corpus)
        json.dump(crow, open(os.path.join(RESULTS, "content_sweep.json"), "w"), indent=1)
        plot_content_sweep(crow, corpus)
        for r in rows:
            if r["calibrated"] and r["validate"]:
                print("task  %-8s tau=%.2f reuse_ok=%d reuse_wrong=%d / %d" % (
                    r["dataset"], r["tau"], r["reuse_ok"], r["reuse_wrong"], r["tasks"]))
        for r in crow:
            if r["tau"] == 0.6:
                print("content %-8s saved=%.1f%% folds=%d/%d lossless=%d/%d answer lines shown in diff=%d/%d (rest identical to base)" % (
                    r["dataset"], 100 * r["saved"], r["folds"], r["files"], r["lossless"], r["folds"],
                    r["answer_lines_explicit"], r["answer_lines_in_folds"]))
        return
    rows = load_rows()
    if not rows:
        sys.exit("no results in results/raw/ yet; run run.py first")
    summary = summarize(rows)
    write_tables(summary)
    write_latex_rows(summary)
    plot_results(summary)
    extra_stats(rows)


if __name__ == "__main__":
    main()
