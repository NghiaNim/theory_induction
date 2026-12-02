# Workstream 1 — formula engine, fitting protocol, search, and synthetic planted-theory eval

Approved 2026-12-01 (chat). Context: `docs/replication/requirements.md`.

## Intent
Get a working, tested theory-search experiment running today, without WRDS data or an LLM key, so that when real
data and the LLM arrive we only plug them in. Everything is checked by evals written before the code.

## Goals
- An expression engine that implements the paper's operators and aggregators exactly (Table A6) and parses the
  binder's grammar (Fig A4), so spines, LLM binder outputs and the paper's published theories share one representation.
- The 72 spines of Table A7 as templates; genomes = spine + slot fills (+ ≤ 2 unary decorations).
- The paper's fitting/R² protocol (Appendix A.3, §5.1): outer coefficients by OLS (rotating folds 1–4 for search),
  inner constants by numerical search once on folds 1–4; evaluation fits on folds 1–4 and scores fold 5; firm bootstrap.
- A GA over genomes (Appendix C.2) with a pluggable bindability gate (the RF proxy plugs in later).
- A synthetic panel that uses the paper's column vocabulary (Fig A8) with a planted "sticky unless bad news" theory
  at the paper's constants, plus a second planted term for multi-round tests.
- Machine-readable paper targets (`evals/paper_targets.yaml`) for later workstreams' scoreboards.

## Non-goals (later workstreams)
WRDS pulls, real feature construction, Ê and m̂ models, LLM proposer/binder/portability calls, RF proxy training.

## Approaches considered
1. **Parallel synthetic-first (picked):** build and validate the engine and search on planted data now.
2. Data-first: wait for WRDS and compute — idles on three blockers.
3. PySR for the main search — cannot express spine fills, cross-spine mutation, or an RF gate; kept only for the
   Fig 20 size-capped baseline.

## Design
- Python 3.12, `uv`, package `src/theory_induction/`, tests in `tests/` (pytest). numpy/pandas/scipy/scikit-learn.
- **Panel:** DataFrame with `firm`, `t`, `fold` (0 = holdout, 1–5), target `dF`, `mhat`, vocabulary columns (float32).
  Families resolve to ordered column lists → 2-D arrays (rows × members, newest first).
- **Expressions:** parsed from strings with Python's `ast` module under a whitelist (no `eval`); evaluated
  vectorized on numpy. Wildcards `c1…`/`k1…` are inner constants. `/` is protected division.
- **Spines:** each template is a grammar string over slots `x1…`/`A1…` and constants `c1…`; a fill substitutes a
  column name (v-slot) or an aggregate call over a family (A-slot).
- **Fitting:** variable projection — for given inner constants, OLS gives intercept + outer coefficient in closed form;
  inner constants by multi-start Nelder–Mead, with quantile grids for hard-gate thresholds and integer grids for `k`.
  Non-finite predictions are zero-filled (as in the paper's evaluation). R² = 1 − SSE/SST on the scored sample.
- **GA:** fixed-size elite population; mutation (swap a fill, move fills to a compatible spine, toggle a unary),
  same-spine per-slot crossover, random immigrants; fitness = rotating-CV R² against `mhat` subject to
  `p_bind ≥ 0.5`; returns the Pareto frontier (R² vs `p_bind`). Default gate until the RF exists: spine list +
  a units check (no differences/sums across units).
- **Synthetic generator:** per-firm AR(1) earnings with a known conditional expectation (Ê), consensus at three
  quarterly horizons evolving by the planted rule for h = 1 and plain stickiness for h = 2, 3; monthly snapshots,
  prices/returns, disagreement and counts as structured noise; lag ladders built by within-firm shifts (the same code
  path the real feature builder will use). `mhat` = planted conditional mean + small noise.

## Evals (written before implementation)
1. Operator/aggregator semantics vs Table A6 (protected div/log, gates, dead zone, NaN propagation, no infinities,
   decay weights incl. negative c, population std, trend slope, k bounds, missing-member renormalization).
2. Parser: grammar coverage, unknown names rejected, node counts.
3. Spines: all 72 present with the slot types of Table A7; each builds and evaluates finitely.
4. Synthetic data identities: lags are within-firm shifts; `theory_sticky_q_b0qtr = yhat_q_h1_b0qtr − Fq2_b1qtr`; ΔF matches its definition.
5. Fitting: recovers the planted constants (β 0.314, γ 0.245, δ 0.54, κ 0.05) within tolerance; CV R² ≤ in-sample R².
6. The paper's 10 published theories (Table A14) parse and evaluate on the vocabulary.
7. Search recovery: the GA finds the planted spine shape and fills, reaching ≥ 95% of the planted R² against `mhat`.
8. Multi-round: round 2 on the residual target finds the second planted term.

## Left to the builder
GA hyperparameters, synthetic process parameters, optimizer restarts, test tolerances (document each choice).
