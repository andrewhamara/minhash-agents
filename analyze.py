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
import tempfile
from collections import defaultdict

import run  # noqa: F401  (puts the submodules on sys.path)
from content import ContentReuse, expand, strip_numbers
from policy import ReusePolicy
from run import DATASETS, DATASETS_DIR, ROOT, load_tasks, load_verifier, passed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = os.path.join(ROOT, "results")       # --results changes these, e.g. for a fresh run
FIGS = os.path.join(RESULTS, "figures")
RUNS = os.path.join(tempfile.gettempdir(), "minhash-agents-runs")   # run.py's default --runs
CONFIG_ORDER = ["baseline", "task", "content", "both"]
# Mid-tone edges carry identity (validated: adjacent pairs, and all pairs for the 3-series scatter);
# fills are pastel tints of the same hues.
EDGES = {"baseline": "#3A75B0", "task": "#DB6B3A", "content": "#2E9A6E", "both": "#9467BD"}


def tint(hex_color, amount=0.6):
    """Mix a colour with white: amount=0 is the colour, 1 is white."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(c + (255 - c) * amount) for c in (r, g, b))


FILLS = {k: tint(v) for k, v in EDGES.items()}
COLORS = EDGES
HATCH = {"baseline": "", "task": "", "content": "////", "both": "...."}
MARKERS = {"baseline": "o", "task": "s", "content": "^", "both": "D"}
CORPUS = ["hosts", "configs", "code", "threads", "logs"]
INK, MUTED, GRID = "#222222", "#555555", "#E3E3E3"
WIDTH = 6.5   # inches: the report's text width, so figures print at their true size

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIX Two Text"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "axes.edgecolor": "#444444", "axes.labelcolor": INK,
    "xtick.color": "#444444", "ytick.color": "#444444", "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def save(fig, name):
    fig.savefig(os.path.join(FIGS, name))
    plt.close(fig)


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
                    t["input_tokens"] / 1e6, format(round(t["time_s"]), ",")))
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
        transcripts = glob.glob(os.path.join(RUNS, cfg, "*", "*", "transcript.json"))
        if not transcripts:   # e.g. a fresh clone: keep the committed numbers rather than zero them
            try:
                out["fold_savings"][cfg] = json.load(open(os.path.join(RESULTS, "extra_stats.json")))["fold_savings"][cfg]
                print("no %s transcripts under %s: keeping the saved fold savings" % (cfg, RUNS))
                continue
            except (OSError, KeyError, ValueError):
                pass
        for tr in transcripts:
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
    plt.rcParams["hatch.linewidth"] = 0.5
    by = {(s["dataset"], s["config"]): s for s in summary}
    datasets = [d for d in DATASETS if (d, "baseline") in by]
    configs = [c for c in CONFIG_ORDER if any((d, c) in by for d in datasets)]
    mean = lambda d, c: by[(d, c)]["input_tokens"] / by[(d, c)]["tasks"] / 1000

    # mean input tokens per task: pastel bars, change vs. baseline above each bar
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    width = 0.8 / len(configs)
    for k, c in enumerate(configs):
        xs = [i + (k - (len(configs) - 1) / 2) * width for i in range(len(datasets))]
        ys = [mean(d, c) for d in datasets]
        ax.bar(xs, ys, width * 0.86, color=FILLS[c], edgecolor=EDGES[c], linewidth=0.7, hatch=HATCH[c], label=c)
        if c != "baseline":
            for x, y, d in zip(xs, ys, datasets):
                ax.text(x, y + 4, ("%+.0f" % (100 * (y / mean(d, "baseline") - 1))).replace("-", "\u2212"), ha="center", va="bottom",
                        fontsize=5.6, color=EDGES[c], rotation=90)
    ax.set_xticks(range(len(datasets)), datasets)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(mean(d, c) for d in datasets for c in configs) * 1.17)
    ax.set_ylabel("input tokens per task (thousands)")
    ax.legend(ncols=len(configs), loc="upper right", handlelength=1.6, columnspacing=1.2)
    ax.text(0.995, 0.80, "numbers: % change vs. baseline", transform=ax.transAxes, ha="right", fontsize=6.5,
            color=MUTED, style="italic")
    save(fig, "tokens_by_dataset.png")

    # efficiency vs correctness as two figures: (a) totals per configuration, (b) token change per dataset
    noise = 8.0
    try:
        noise = 100 * abs(json.load(open(os.path.join(RESULTS, "extra_stats.json")))["noise_floor"]["aggregate"])
    except (OSError, KeyError, ValueError):
        pass
    others = [c for c in configs if c != "baseline"]

    def total(c, key):
        rs = [s for s in summary if s["config"] == c]
        n = sum(s["tasks"] for s in rs)
        return sum(s[key] * (s["tasks"] if key == "accuracy" else 1) for s in rs) / (n if key == "accuracy" else 1)

    fig, ax = plt.subplots(figsize=(3.1, 2.5))
    ax.axvspan(-noise, noise, color="#EFEDE8", lw=0, zorder=0)
    ax.axhline(0, color="#9A9A9A", lw=0.6, zorder=1)
    ax.axvline(0, color="#9A9A9A", lw=0.6, zorder=1)
    for c in others:
        x = 100 * (total(c, "input_tokens") / total("baseline", "input_tokens") - 1)
        y = 100 * (total(c, "accuracy") - total("baseline", "accuracy"))
        ax.scatter([x], [y], s=70, marker=MARKERS[c], facecolors=FILLS[c], edgecolors=EDGES[c], linewidths=1.3,
                   zorder=3)
        label = ("%s\n%+.0f%% tokens, %+.1f pts" % (c, x, y)).replace("-", "\u2212")
        dx, dy, ha, va = {"task": (10, -1, "left", "top"), "both": (0, -11, "center", "top"),
                          "content": (0, -11, "center", "top")}[c]
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7,
                    color=EDGES[c], linespacing=1.1)
    ax.text(0, -2.85, "noise", ha="center", va="bottom", fontsize=6.5, color=MUTED, style="italic")
    ax.set_xlim(-45, 22)
    ax.set_ylim(-3, 2)
    ax.set_xlabel("change in input tokens (%)")
    ax.set_ylabel("change in accuracy (points)")
    save(fig, "efficiency_overall.png")

    fig, ax = plt.subplots(figsize=(3.1, 2.5))
    ax.axvspan(-noise, noise, color="#EFEDE8", lw=0, zorder=0)
    ax.axvline(0, color="#9A9A9A", lw=0.6, zorder=1)
    rows = list(reversed(datasets))
    offset = {"task": 0.22, "content": 0.0, "both": -0.22}
    for c in others:
        xs = [100 * (by[(d, c)]["input_tokens"] / by[(d, "baseline")]["input_tokens"] - 1) for d in rows]
        ax.scatter(xs, [i + offset[c] for i in range(len(rows))], s=18, marker=MARKERS[c], facecolors=FILLS[c],
                   edgecolors=EDGES[c], linewidths=0.8, label=c, zorder=3)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-55, 65)
    ax.set_xlabel("change in input tokens (%)")
    ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2, fontsize=7)
    save(fig, "efficiency_by_dataset.png")

    # overhead vs savings for the combined configuration, with the ratio over each pair
    if all((d, "both") in by for d in datasets):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
        saved = [(by[(d, "baseline")]["time_s"] - by[(d, "both")]["time_s"]) for d in datasets]
        over = [by[(d, "both")]["lookup_s"] + by[(d, "both")]["content_s"] for d in datasets]
        xs = list(range(len(datasets)))
        ax.bar([x - 0.19 for x in xs], saved, 0.34, color=FILLS["baseline"], edgecolor=EDGES["baseline"],
               linewidth=0.7, label="wall-clock time saved vs. baseline")
        ax.bar([x + 0.19 for x in xs], over, 0.34, color=FILLS["task"], edgecolor=EDGES["task"], linewidth=0.7,
               hatch="////", label="MinHash lookup + diff overhead")
        for x, sv, ov in zip(xs, saved, over):
            ax.text(x, max(sv, ov) * 1.45, "\u00d7%d" % round(sv / ov), ha="center", va="bottom", fontsize=7.5,
                    color=INK)
        ax.set_xticks(xs, datasets)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_yscale("log")
        ax.set_ylim(0.3, max(saved + over) * 14)
        ax.set_ylabel("seconds (log scale)")
        ax.legend(ncols=2, loc="upper left")
        save(fig, "overhead_vs_savings.png")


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
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ncol = (len(datasets) + 1) // 2
    good, bad = "baseline", "task"
    fig, axes = plt.subplots(2, ncol, figsize=(WIDTH, 3.5), sharex=True, sharey=True)
    for ax, d in zip(axes.flat, datasets):
        cal = next(r for r in rows if r["dataset"] == d and r["validate"] and r["calibrated"])
        ax.axvspan(cal["tau"], 1.0, color="#F4F2EE", lw=0, zorder=0)
        for validate, ls in ((True, "-"), (False, (0, (3, 1.5)))):
            rs = sorted([r for r in rows if r["dataset"] == d and r["validate"] == validate and not r["calibrated"]],
                        key=lambda r: r["tau"])
            taus = [r["tau"] for r in rs]
            ok = [100 * r["reuse_ok"] / r["tasks"] for r in rs]
            wrong = [100 * r["reuse_wrong"] / r["tasks"] for r in rs]
            if not validate:   # the wrong answers that key validation prevents
                ax.fill_between(taus, wrong, color=FILLS[bad], alpha=0.75, lw=0, zorder=1)
            ax.plot(taus, ok, ls=ls, lw=1.1, color=EDGES[good], zorder=2)
            ax.plot(taus, wrong, ls=ls, lw=1.1, color=EDGES[bad], zorder=2)
        ax.axvline(cal["tau"], color="#6E6E6E", lw=0.7, ls=":", zorder=3)
        ax.set_title("%s ($\\tau$ = %.2f)" % (d, cal["tau"]), pad=3)
        ax.set_xticks([0.2, 0.5, 0.8])
        ax.set_xlim(0.05, 0.95)
        ax.set_ylim(0, 45)
    for ax in axes[-1]:
        ax.set_xlabel("threshold $\\tau$")
    for ax in axes[:, 0]:
        ax.set_ylabel("% of tasks")
    handles = [Line2D([], [], color=EDGES[good], lw=1.1, label="correct reuse"),
               Line2D([], [], color=EDGES[bad], lw=1.1, label="wrong reuse"),
               Line2D([], [], color="#444444", lw=1.1, label="key + MinHash"),
               Line2D([], [], color="#444444", lw=1.1, ls=(0, (3, 1.5)), label="MinHash only"),
               Patch(facecolor=FILLS[bad], edgecolor="none", label="wrong reuse without key check"),
               Patch(facecolor="#F4F2EE", edgecolor="none", label="reuse allowed at calibrated $\\tau$")]
    fig.legend(handles=handles, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.04), columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=0.6, w_pad=0.4)
    save(fig, "task_threshold_sweep.png")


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
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    series = [d for d in datasets if any(r["dataset"] == d and r["saved"] > 0 for r in rows)]
    flat = [d for d in datasets if d not in series]           # never fold: drawn once, together
    keys = ["baseline", "task", "content", "both"]
    markers = ["o", "s", "^", "D"]
    groups = [(d, [d]) for d in series] + ([(" and ".join(flat) + " (never fold)", flat)] if flat else [])
    for (label, members), key, marker in zip(groups, keys, markers):
        rs = sorted([r for r in rows if r["dataset"] == members[0]], key=lambda r: r["tau"])
        ax.plot([r["tau"] for r in rs], [100 * r["saved"] for r in rs], lw=1.2, color=EDGES[key], zorder=2,
                marker=marker, ms=3.5, mfc=FILLS[key], mec=EDGES[key], mew=0.8, label=label)
    ax.axvline(0.6, color="#6E6E6E", lw=0.7, ls=":", zorder=1)
    ax.set_xlim(0.27, 0.98)
    ax.set_xlabel("content threshold $\\tau_c$")
    ax.set_ylabel("characters saved (%)")
    ax.set_ylim(-3, 70)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.07), handletextpad=0.4, ncols=2)
    save(fig, "content_threshold_sweep.png")


def main(argv=None):
    global RESULTS, FIGS, RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="run the threshold sweeps (no model calls)")
    ap.add_argument("--plots", action="store_true", help="redraw all figures from saved results only")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--results", default=RESULTS, help="results folder written by run.py --out")
    ap.add_argument("--runs", default=RUNS, help="working directories written by run.py --runs (transcripts)")
    args = ap.parse_args(argv)
    RESULTS, FIGS, RUNS = args.results, os.path.join(args.results, "figures"), args.runs
    datasets = args.datasets.split(",")
    os.makedirs(FIGS, exist_ok=True)
    if args.plots:
        plot_results(summarize(load_rows()))
        plot_task_sweep(json.load(open(os.path.join(RESULTS, "task_sweep.json"))), datasets)
        corpus = [d for d in datasets if d in CORPUS]
        plot_content_sweep(json.load(open(os.path.join(RESULTS, "content_sweep.json"))), corpus)
        return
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
