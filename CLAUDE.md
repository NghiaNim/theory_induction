# CLAUDE.md

Replication and extension of Ma, Mullainathan & Rambachan (Nov 2026), *Machine Learning as a Tool for Theory
Induction*: ML black box → spine-based symbolic regression under a bindability gate → LLM portability loop →
theories of analyst expectations. Goal: our own Figure 11, then extensions.

**The rule: build the eval before the experiment.** No pipeline change, extension, or run is trusted until a test
or target says what "right" looks like and you have watched it fail.

## Commands

```bash
uv sync
scripts/eval                              # fast suite (-m "not slow"), ~20 s, must stay green and under 2 min
scripts/eval slow                         # search recovery + multi-round experiment, ~11 min: run in the background
scripts/eval tests/test_fit.py::test_x    # just these evals; any pytest args. `fast ARGS` / `slow ARGS` narrow a suite
uv run python scripts/run_synthetic_experiment.py --rounds 2 --generations 30 --restarts 2
scripts/sherlock submit synthetic --generations 30         # Sherlock: push, snapshot, sbatch; returns at once, job runs headless
scripts/sherlock status | log [RUN] | peek [RUN] | fetch [RUN]  # one squeue+sacct / log tail / one-screen digest (rounds, R², spend) / copy back
scripts/sherlock push | setup | secrets                    # code to Sherlock / image + .venv + fast suite in a job / .env (600)
scripts/sherlock plan synthetic --vocab full ARGS          # cores, time, memory from jobs/sizing.json (offline, no submit)
scripts/sherlock submit --auto [--free N] synthetic ARGS   # submit with that plan; your -c/-t/--mem win; meta.json "sizing"
scripts/sherlock calibrate                                 # refit jobs/sizing.json from finished runs; review and commit it
.venv/bin/python scripts/summarize_synthetic.py results/sherlock/RUN...  # per-seed table + verdict (rules v1, v2)
# Real-data pipeline (docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md), on Sherlock; ARGS take absolute
# paths or paths relative to the run dir (jobs cd there; $RUN_DIR/$WORK in ARGS are not expanded). Chain with
# --dependency=afterok:JOB before the job name.
scripts/sherlock submit panel                                              # raw WRDS -> out/panel.parquet + summary.json (D1-D4)
scripts/sherlock submit theories --panel P --raw R --out out/panel_full.parquet  # fundamentals, yhat, theory cols, known.json (K1/K2)
scripts/sherlock submit mhat --panel P --out out/panel_mhat.parquet        # black box + mhat_report.json (K3/K4/S1)
scripts/sherlock submit figure11 --panel P --out out --published           # Figure 11 with the paper's ten theories (stage 3)
scripts/sherlock submit labels --panel P --prompts DIR --out F --n N --budget USD   # LLM labels (paid; key via `secrets`)
scripts/sherlock submit py scripts/train_gate.py --labels F --out out/gate.pkl  # RF bindability proxy + gate_report.json (S2)
scripts/sherlock submit induction --panel P --gate G --prompts DIR --out out --budget USD  # induction rounds -> theories.json
scripts/sherlock submit figure11 --panel P --out out --theories theories.json         # our Figure 11 (stage 7)
```
LLM prompts live in git-ignored `data/prompts/` (unreleased-paper text), copied to `$PROJECT/data/prompts` on Sherlock.

**Long jobs get a watcher (rule).** Whenever a job or dependency chain will run longer than ~30 min, start a watcher
in the background (`Agent`, `subagent_type: "watcher"`, `.claude/agents/watcher.md`), or hand the user the watcher
prompt to run in its own session with `/loop`. It is read-only and bounded: checks at most every 10 min with
`ssh -o BatchMode=yes`, reads job states, log tails and checkpoints (`scripts/sherlock peek`), reports a one-line
status each check and flags anomalies (FAILED/TIMEOUT/OOM, tracebacks, OpenRouter 4xx/5xx, spend near the cap, no
progress for two expected intervals, numbers far from the expected ranges you give it), never cancels, resubmits or
edits anything, and stops when the watched jobs end. Give it the job IDs, run IDs, expected durations and numbers.

`/log` dispatches the `scribe` agent (`.claude/agents/scribe.md`), which appends to `docs/log/`, commits only that, runs
the pre-push checks and pushes the branch. A Stop hook (`scripts/scribe-check`, `.claude/settings.json`) asks for it when
commits since the last log entry exist, at most every 30 min (`SCRIBE_INTERVAL` seconds).

`/eval` wraps `scripts/eval`. Every mode keeps `-W error::RuntimeWarning`; full output lands in `results/evals/`
and the summary names the log. Don't call `uv run pytest` directly.

**Sherlock** (heavy runs, WRDS data, LLM runs at scale): `/sherlock` wraps `scripts/sherlock`; layout, persistence and
containment in `docs/superpowers/specs/2026-12-03-sherlock-runs-design.md`. Sherlock is CentOS 7 (glibc 2.17): Python
runs only inside the digest-pinned Apptainer image (`jobs/_env.sh`), never on the host's modules. Read `/etc/agents/AGENTS.md` on Sherlock
every session; it binds agents (jobs not login nodes, no polling loops, no purge workarounds). Needs the user's
`ssh -fN sherlock` connection to submit; jobs never depend on the laptop (no `--wait`; chain with `--dependency`).

## Eval layers (use the cheapest one that can fail)

| Layer | Where | Use it for |
|---|---|---|
| Paper semantics | `tests/test_ops.py`, `test_expr.py`, `test_spines.py`, `test_vocab.py` | Any change to operators (Table A6), grammar (Fig A4), spines (Table A7), vocabulary (Fig A8). Cite the table. |
| Planted synthetic recovery | `synth.py` (`PlantedSpec`), `tests/test_fit.py`, `test_search.py`, `test_experiment.py` | Any change to fitting, search, gating, or rounds: plant the mechanism, prove the code recovers its constants and structure. |
| Frozen published theories | `paper_theories.py` (Tables A3, A14, A16) | First check on real data: refit the paper's 15 theories on our fold 5 and compare with Fig 1 / Fig 11 before running any induction. |
| Paper targets | `evals/paper_targets.yaml` via `targets.check(id, value)` | Scoreboard for every real-data result; add a target before reporting a new number. |
| LLM components (to build) | — | Proposer/binder round-trip on the 10 published formulas, Table A8 labeled fills, Fig 20 formula must fail, Fig 8 jargon share. Build these before any paid LLM run. |

## How to extend

The main agent writes evals and dispatches; subagents make them pass (full loop in `~/.claude/CLAUDE.md`).

1. Main agent: state the claim as a test: a planted mechanism (new `PlantedSpec` term), a paper number (new YAML
   target), or a semantic property. `/eval <id>`, see it fail for the right reason, commit the eval, `scripts/eval pin`.
2. Subagent: implement the smallest change until `scripts/eval <id>` and `scripts/eval` pass; anything touching
   search also needs `scripts/eval slow`. Don't commit, and never edit eval files: `tests/`, `evals/`, `synth.py`,
   `paper_theories.py`, `targets.py` (the `eval_paths` list in `scripts/eval`).
3. Record judgment calls (what you decided, why, the cost if wrong) in `docs/replication/decisions.md`.

## Hard-won rules

- **Never guess.** Tie every claim to its source (paper page/table, file:line, a test). If something is an
  inference or an estimate, say so where you write it.
- **Stochastic search: measure, never cherry-pick.** Check recovery across several seeds; a fast test may assert
  only what holds for every seed measured. Use `run_search_restarts` (paper fn 26) rather than a lucky seed.
- **Later rounds maximize marginal R²:** earlier theories enter as fixed `controls`; never residualize only the target.
- **Rendered expressions must round-trip to the same tree** (protected division is not associative).
- **Paper conventions:** missing inputs zero-filled (`Frame(df, vocab, fill_missing=0.0)`, Table A4); real panels
  use `vocab.restrict(admitted_columns(df, vocab))`; folds 1–4 search, fold 5 scores, fold 0 holdout is untouched (folds are not yet stratified as in Fig A1).
- **A units-only gate lets unbindable tricks through** (exp/log hacks, near-equivalent self-gated forms). Expect
  this until the LLM/RF bindability gate exists; don't read meaning into ungated search output.
- Column and family names exactly as Fig A8. Keep laptop limits in mind: 8 GB RAM; the full 9,606-column matrix
  needs a bigger machine.

## Data and safety

- WRDS credentials live only in `~/.pgpass`, never in the repo. Duo push goes to the account holder's phone; pull raw
  tables once, then work from local parquet in `data/` (git-ignored).
- `external/` holds read-only clones of the ZZL (2025) and vBHL (2023) code: read them, never execute them.
- The repo is public: no WRDS data, no credentials, and not the unreleased paper PDF.

## Docs

`docs/replication/requirements.md` (what the paper specifies vs. leaves open, blockers, targets) ·
`docs/replication/decisions.md` (rulings and known gaps) · `docs/superpowers/` (designs and plans) ·
`docs/log/` (the work log).

**Work log (rule):** every piece of work goes into `docs/log/YYYY-MM-DD.md`, one file per day, indexed in
`docs/log/README.md`: what was done, the numbers, decisions (pointing to `decisions.md`), and evidence (commits, run
IDs, job IDs). Append after each batch of work via `/log` (the `scribe` agent writes, commits and pushes it).
Public repo: no secrets, IP addresses, emails, or WRDS rows.
