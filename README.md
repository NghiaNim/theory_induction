# theory_induction

Replication of Ma, Mullainathan & Rambachan (Nov 2026), *Machine Learning as a Tool for Theory Induction*
(`f251988.pdf`). Goal: reproduce the full induction pipeline (our own Figure 11), then extend it.

- What the paper specifies, what it leaves open, data sources, blockers, and the replication targets:
  [`docs/replication/requirements.md`](docs/replication/requirements.md)
- Paper numbers with tolerances, machine-readable: [`evals/paper_targets.yaml`](evals/paper_targets.yaml)
- Workstream 1 (formula engine, fitting protocol, search, synthetic eval) design and plan:
  [`docs/superpowers/specs/`](docs/superpowers/specs/), [`docs/superpowers/plans/`](docs/superpowers/plans/)

## Setup

```bash
uv sync                      # Python 3.12 environment from pyproject.toml, in .venv
scripts/eval                 # fast suite (~20 s); summary on screen, full log in results/evals/
scripts/eval slow            # search-recovery and multi-round tests (~11 min)
```

## Running on Sherlock

Heavy runs and the WRDS data live on Stanford's Sherlock cluster. Open one SSH connection yourself
(`ssh -fN sherlock`, password + Duo; host alias with `ControlMaster` in `~/.ssh/config`), then:

```bash
scripts/sherlock setup                                        # build .venv on Sherlock and run the fast suite there
scripts/sherlock submit --array 0-7 synthetic --generations 200  # options before the job name go to sbatch
scripts/sherlock plan synthetic --vocab full --generations 500 --restarts 3  # cores, time, memory (offline)
scripts/sherlock submit --auto synthetic --vocab full --generations 500 --restarts 3  # submit with that plan
scripts/sherlock status                                       # squeue + recent sacct
scripts/sherlock fetch                                        # newest run -> results/sherlock/<run>/
scripts/sherlock calibrate                                    # refit jobs/sizing.json from finished runs
```

Each run gets its own directory on `$GROUP_SCRATCH` with a snapshot of the code, the commit and uncommitted diff, and
package versions. Design: [`docs/superpowers/specs/2026-12-03-sherlock-runs-design.md`](docs/superpowers/specs/2026-12-03-sherlock-runs-design.md).
Job sizing (a measured model of run time by cores, `jobs/sizing.json`):
[`docs/superpowers/specs/2026-12-04-job-sizing-design.md`](docs/superpowers/specs/2026-12-04-job-sizing-design.md).

## Synthetic experiment (no data or API key needed)

```bash
uv run python scripts/run_synthetic_experiment.py --firms 2000 --quarters 40 --rounds 2 --generations 30
```

Builds a panel on the paper's 765-column vocabulary with a planted "sticky unless bad news" + "worst recent
return" theory, runs two rounds of spine search against the black box (residualized after round 1), and scores
what it finds on fold 5 against the known and published theories. Report goes to `results/synthetic/`.

## Layout

| Module | Paper reference |
|---|---|
| `vocab.py` | column vocabulary and families (Fig A8, Tables A4–A5) |
| `ops.py` | operations and aggregates (Table A6) |
| `expr.py`, `frame.py` | binder grammar (Fig A4): parse, render, evaluate |
| `spines.py` | the 72 spines (Table A7) and genomes |
| `fit.py` | R² protocols (Appendix A.3, §5.1), firm bootstrap, residualization |
| `search.py`, `gate.py` | genetic search (Appendix C.2) and the bindability gate interface (§4.5) |
| `paper_theories.py` | the five known (Table A3) and ten published theories (Tables A14, A16) |
| `synth.py`, `experiment.py` | planted synthetic panels and the multi-round experiment |

`external/` (git-ignored) holds read-only clones of the Zhang–Zhu–Linnainmaa (2025) and
van Binsbergen–Han–Lopez-Lira (2023) code used as references for the data build.
