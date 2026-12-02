# CLAUDE.md

Replication and extension of Ma, Mullainathan & Rambachan (Nov 2026), *Machine Learning as a Tool for Theory
Induction*: ML black box → spine-based symbolic regression under a bindability gate → LLM portability loop →
theories of analyst expectations. Goal: our own Figure 11, then extensions.

**The rule: build the eval before the experiment.** No pipeline change, extension, or run is trusted until a test
or target says what "right" looks like and you have watched it fail.

## Commands

```bash
uv sync
uv run pytest -m "not slow" -W error::RuntimeWarning   # fast suite, ~15 s, must stay green and under 2 min
uv run pytest -m slow                                   # search recovery + multi-round experiment, ~11 min
uv run python scripts/run_synthetic_experiment.py --rounds 2 --generations 30 --restarts 2
```

## Eval layers (use the cheapest one that can fail)

| Layer | Where | Use it for |
|---|---|---|
| Paper semantics | `tests/test_ops.py`, `test_expr.py`, `test_spines.py`, `test_vocab.py` | Any change to operators (Table A6), grammar (Fig A4), spines (Table A7), vocabulary (Fig A8). Cite the table. |
| Planted synthetic recovery | `synth.py` (`PlantedSpec`), `tests/test_fit.py`, `test_search.py`, `test_experiment.py` | Any change to fitting, search, gating, or rounds: plant the mechanism, prove the code recovers its constants and structure. |
| Frozen published theories | `paper_theories.py` (Tables A3, A14, A16) | First check on real data: refit the paper's 15 theories on our fold 5 and compare with Fig 1 / Fig 11 before running any induction. |
| Paper targets | `evals/paper_targets.yaml` via `targets.check(id, value)` | Scoreboard for every real-data result; add a target before reporting a new number. |
| LLM components (to build) | — | Proposer/binder round-trip on the 10 published formulas, Table A8 labeled fills, Fig 20 formula must fail, Fig 8 jargon share. Build these before any paid LLM run. |

## How to extend

1. State the claim as a test: a planted mechanism (new `PlantedSpec` term), a paper number (new YAML target), or
   a semantic property. Run it and see it fail for the right reason.
2. Implement the smallest change; run the fast suite; run `-m slow` for anything touching search.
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
`docs/replication/decisions.md` (rulings and known gaps) · `docs/superpowers/` (workstream 1 design and plan).
