# MinHash for efficient agent trajectories (COMP 480/580, Assignment 2)

Three modules implement the assignment; two more run and analyse the experiments:

| file | role |
|---|---|
| `minhash.py` | MinHash (word 3-shingles, 128 universal hashes, seed 580) and banded LSH (32 bands × 4 rows) |
| `policy.py` | task-level reuse: LSH retrieval + key validation + a similarity threshold calibrated from `history.jsonl` |
| `content.py` | content-level reuse: wraps `read_file`/`bash`, folds near-duplicate outputs into an exact, lossless line diff |
| `run.py` | runs baseline / task / content / both through the unmodified Spartacus harness and each `verify.py` |
| `analyze.py` | summary tables, figures and the offline threshold sweeps |

The harness and the datasets are git submodules pinned to the commits used, and are not modified:
`external/Spartacus` (sahiljoshi515/Spartacus @ 711db62) and
`external/Assignment2_COMP_580` (@ a7c5076). The core code is standard-library only.

## Setup

Python 3.9 or newer (tested on 3.14).

```sh
git clone --recursive https://github.com/andrewhamara/minhash-agents && cd minhash-agents
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # matplotlib + pytest, for analysis/tests
```

## Reproduce

The per-task results of the reported run are committed in `results/raw`, so everything except
`run.py` works offline:

```sh
.venv/bin/python -m pytest -q tests          # estimator, LSH, policy safety, lossless folds
.venv/bin/python analyze.py --offline        # threshold sweeps, no model calls
.venv/bin/python analyze.py                  # results/summary.md, figures, report tables
.venv/bin/python analyze.py --plots          # redraw figures only
```

A fresh run of the experiments (4 configs x 8 datasets x first 35 tasks, `gemini-3.5-flash-lite`)
needs a key and new output folders, because `run.py` skips tasks already in its output:

```sh
mkdir -p ~/.config/spartacus && echo "GEMINI_API_KEY=..." > ~/.config/spartacus/env   # or export GEMINI_API_KEY
.venv/bin/python run.py --limit 35 --workers 4 --out new_results --runs new_runs
.venv/bin/python analyze.py --results new_results --runs new_runs
```

The write-up is `report/report.pdf` (source `report/report.tex`, built with `tectonic report.tex`).
Four parallel jobs keep the run under Gemini's per-minute token limit. The agent's working
directories default to a temp folder outside the repo, away from the datasets' `hidden/`.
`analyze.py` takes the token savings of content folds from those transcripts; without them it keeps
the committed numbers.

To run on regenerated or held-out tasks, point `run.py --data-root` at a folder with the same layout
(`<dataset>/env`, `<dataset>/hidden`), e.g. one written by a dataset's `generate.py --out DIR`. A
dataset without its own `verify.py` is graded by the bundled verifier against that folder's labels.

`run.py` is resumable: rerunning skips finished tasks and retries tasks that hit an API error.
Use `--limit N` for a quick pilot on the first N tasks of each dataset.

Fixed settings in every configuration: model `gemini-3.5-flash-lite`, the same prompt, `max_turns=40`,
MinHash seed 580. The harness fixes the sampling temperature at 0.4 and has no seed option, so model
runs aren't bit-for-bit reproducible. The MinHash, policy and content layers are deterministic.
