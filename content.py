"""Content-level reuse: fold a tool output that repeats an earlier one into its exact diff.

Within one trajectory the agent often reads files that are near-copies of each other
(nine environment configs from one template, nine host inventories). Every byte it
reads is re-sent as input on every later turn, so a repeated file is paid for again
and again. Here each tool output is MinHash-ed (word 3-shingles, numbers masked so
two files that differ only in values still match) and looked up with LSH among the
outputs already shown *in full* in this trajectory. If one is similar enough, the
model gets a `[reuse]` reference to it plus the exact line diff instead of the file.

Safety: the diff is computed on the raw, unmasked lines, so every changed number,
identifier or key is shown verbatim, and removed lines are listed too; `expand()`
rebuilds the full output from the base and the fold, and the tests check it is exact.
Folds only ever point at an output that was shown in full (one hop). An output that
prints several files (`for f in config/*; do echo "== $f"; cat $f; done`) is split at
its file-name header lines and each file is folded on its own, against files read
earlier or printed earlier in the same output. If the fold
is not clearly smaller (max_ratio), the output is short, or nothing is similar
enough, the original output is returned unchanged.

Plugs into Spartacus without modifying it: Harness(extra_tools=ContentReuse(wd).tools())
replaces read_file and bash by wrappers that call the original tools and then fold().
"""

import difflib
import hashlib
import os
import re
import time

from minhash import MinHashIndex
from spartacus import tools as sp_tools

HEADER = "[reuse]"


class ContentReuse:
    def __init__(self, workdir, tau=0.6, max_ratio=0.5, min_chars=300):
        self.workdir = workdir
        self.tau, self.max_ratio, self.min_chars = tau, max_ratio, min_chars
        self.core = {t.name: t for t in sp_tools.core_tools(workdir)}
        self.index = MinHashIndex(mask_numbers=True)
        self.bases = {}      # label -> list of raw lines of an output shown in full
        self.exact = {}      # sha1 of raw lines -> label
        self.folded = set()  # labels that were shown folded: a second read shows them in full
        self.stats = []      # one dict per tool call, for the experiment log

    # -- the wrapped tools (same names, descriptions and parameters as the originals) --
    def tools(self):
        core = self.core

        @sp_tools.tool("Read a file, with line numbers",
                       path="File to read, relative to the working directory")
        def read_file(path):
            output = core["read_file"].run(path=path)
            return self.fold(os.path.normpath(str(path)), output, numbered=True, tool="read_file")

        @sp_tools.tool("Run a shell command in the working directory",
                       command="Command line, run through the shell",
                       timeout="Seconds to wait before killing it")
        def bash(command, timeout="120"):
            output = core["bash"].run(command=command, timeout=timeout)
            label = "output #%d of `%s`" % (len(self.stats) + 1, str(command)[:80])   # unique per call
            return self.fold(label, output, numbered=False, tool="bash")

        return [read_file, bash]

    # -- folding -------------------------------------------------------------------------
    def fold(self, label, output, numbered=False, tool="tool"):
        """The output itself, or a version with repeated content replaced by `[reuse]` diffs."""
        start = time.perf_counter()
        result, info = self._fold(label, output, numbered)
        info.update(tool=tool, label=label, orig_chars=len(output), out_chars=len(result),
                    seconds=time.perf_counter() - start)
        self.stats.append(info)
        return result

    def _fold(self, label, output, numbered):
        lines = strip_numbers(output) if numbered else output.split("\n")
        if lines is None or output.startswith(("ERROR", "BLOCKED")) or len(output) < self.min_chars:
            return output, {"folded": False, "reason": "short or not foldable"}
        segments = None if numbered else split_segments(lines, self._paths())
        if segments:   # one output printing several files: fold each file on its own
            return self._fold_segments(output, segments)
        if _CUT.search(output):   # bash cut the middle out: the model never saw it whole, so never a base
            return output, {"folded": False, "reason": "truncated output"}
        folded, info = self._fold_block(label, lines)
        return ("\n".join(folded) if folded else output), info

    def _fold_segments(self, output, segments):
        out, n_folded, bases = [], 0, []
        for header, path, body in segments:
            if header is not None:
                out.append(header)
            folded = None
            whole = not any(_CUT.match(line) for line in body)   # the segment bash cut into is partial
            if path and whole and len("\n".join(body)) >= self.min_chars:
                folded, info = self._fold_block(path, body)
            if folded:
                n_folded += 1
                bases.append(info["base"])
            out.extend(folded or body)
        if not n_folded:
            return output, {"folded": False, "reason": "no segment folded", "segments": len(segments)}
        return "\n".join(out), {"folded": True, "segments": len(segments), "segments_folded": n_folded,
                                "base": bases[0], "bases": bases}

    def _fold_block(self, label, lines):
        """Fold one block of lines against an earlier full block; None when it is shown in full."""
        text = "\n".join(lines)
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if digest in self.exact:
            base = self.exact[digest]
            return (["%s %s is identical to %s, shown in full earlier (%d lines)."
                     % (HEADER, label, base, len(lines))], {"folded": True, "base": base, "est_j": 1.0})
        sig = self.index.signature(text)
        hits = [h for h in self.index.query(sig=sig) if h[0] != label]
        info = {"folded": False, "est_j": hits[0][1] if hits else 0.0, "base": hits[0][0] if hits else None}
        if label in self.folded:   # asked for again after a fold: show it in full this time
            info["reason"] = "re-read after fold"
        elif hits and hits[0][1] >= self.tau:
            base = hits[0][0]
            folded = render_fold(label, base, self.bases[base], lines)
            if len(folded) <= self.max_ratio * len(text):
                info["folded"] = True
                self.folded.add(label)
                return folded.split("\n"), info
            info["reason"] = "insufficient savings"
        else:
            info["reason"] = "no similar earlier output"
        base_label, k = label, 1        # shown in full: it may serve as a base from now on,
        while base_label in self.bases:   # under a label no other base shares (a changed file
            k += 1                        # read again becomes "path (read 2)")
            base_label = "%s (read %d)" % (label, k)
        self.bases[base_label] = lines
        self.exact.setdefault(digest, base_label)
        self.index.add(base_label, text, sig=sig)
        self.folded.discard(label)
        return None, info

    def _paths(self):
        paths = []
        for base, dirs, files in os.walk(self.workdir):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            paths += [os.path.relpath(os.path.join(base, f), self.workdir) for f in files]
        return sorted(paths, key=lambda p: (-len(p), p))   # longest first: logs/a-10.log before logs/a-1.log


_GREP_LINE = re.compile(r"^\S+:\d+[:-]")
_CUT = re.compile(r"^\.\.\. \d+ characters cut \.\.\.$", re.M)   # the marker Spartacus's bash leaves


def split_segments(lines, paths):
    """[(header line, path, body lines)] when an output prints two or more files, else None.

    A header is a short line naming an existing file (`=== config/dev.yaml`, `==> a.log <==`,
    `File: x`) with at most two other words; grep-style `path:12: text` lines never are.
    Text before the first header is kept as a segment with no header and no path.
    """
    heads = []
    for i, line in enumerate(lines):
        if _GREP_LINE.match(line):
            continue
        for path in paths:
            if path in line:
                rest = line.replace(path, " ").replace(os.path.basename(path), " ")
                if len(re.findall(r"[A-Za-z0-9]+", rest)) <= 2:
                    heads.append((i, path))
                break
    if len(heads) < 2:
        return None
    segments = [(None, None, lines[:heads[0][0]])] if heads[0][0] else []
    for k, (i, path) in enumerate(heads):
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        segments.append((lines[i], path, lines[i + 1:end]))
    return segments


def strip_numbers(output):
    """read_file's "N<TAB>line" lines back to raw lines; None if it is not that shape."""
    raw = []
    for n, line in enumerate(output.split("\n"), 1):
        num, tab, rest = line.partition("\t")
        if not tab or num != str(n):
            return None   # empty file, truncation note or an error: leave it alone
        raw.append(rest)
    return raw


def render_fold(label, base_label, base, new):
    """Header, then the exact line diff of `new` against `base`.

    `~ N: text`  line N of the new output, replacing the base line at the same place
                 (`~ N (base M): text` when the base line number differs)
    `+ N: text`  line N of the new output, with no counterpart in the base
    `- base M: text`  line M of the base, absent from the new output
    """
    out = ["%s %s = %s (shown in full earlier) except the lines below; all other lines are "
           "identical, in the same order. `~ N:` changed line N, `+ N:` added line N, "
           "`- base M:` line M of %s that is absent here. %s has %d lines."
           % (HEADER, label, base_label, base_label, label, len(new))]
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, base, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and i2 - i1 == j2 - j1:
            out += ["~ %d%s: %s" % (j + 1, "" if i == j else " (base %d)" % (i + 1), new[j])
                    for i, j in zip(range(i1, i2), range(j1, j2))]
            continue
        out += ["- base %d: %s" % (i + 1, base[i]) for i in range(i1, i2)]
        out += ["+ %d: %s" % (j + 1, new[j]) for j in range(j1, j2)]
    return "\n".join(out)


_LINE = re.compile(r"^([~+]) (\d+)(?: \(base (\d+)\))?: (.*)$")
_MINUS = re.compile(r"^- base (\d+): (.*)$")


def expand(base, folded):
    """Rebuild the new output's lines from the base lines and a fold (used by tests and analysis)."""
    lines = folded.split("\n")
    total = int(re.search(r"has (\d+) lines\.$", lines[0]).group(1))
    added, removed = {}, set()
    for line in lines[1:]:
        m = _LINE.match(line)
        if m:
            sign, n, m_base, text = m.groups()
            added[int(n)] = text
            if sign == "~":
                removed.add(int(m_base or n))
            continue
        removed.add(int(_MINUS.match(line).group(1)))
    kept = iter(line for i, line in enumerate(base, 1) if i not in removed)
    return [added[n] if n in added else next(kept) for n in range(1, total + 1)]
