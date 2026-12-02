# Workstream 1 — Engine, Fitting, Search, Synthetic Eval — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A tested formula engine, fitting protocol and spine-based GA that recovers a planted theory from a synthetic panel built on the paper's column vocabulary.

**Architecture:** `vocab` defines the 765-column Fig A8 vocabulary and 89 families with metadata; `ops` implements Table A6; `expr` parses the binder grammar into an AST and evaluates it on a `Frame`; `spines` holds the 72 Table A7 templates and genomes; `fit` implements the A.3/§5.1 protocols; `search` is the GA; `synth` generates planted panels; `paper_theories` encodes Tables A3/A14.

**Tech Stack:** Python 3.12, uv, numpy, pandas, scipy, scikit-learn, pyarrow, pyyaml, pytest.

**Spec:** `docs/superpowers/specs/2026-12-01-workstream1-engine-design.md` (context: `docs/replication/requirements.md`)

## Global Constraints

- Python ≥ 3.12; dependencies limited to the tech stack above; no network access in code or tests.
- Compute in float64; store panel columns as float32.
- Every random process takes an explicit `seed`; same seed → identical output.
- `pytest -m "not slow"` completes in under 2 minutes on the 8 GB laptop; `slow` tests are opt-in.
- Column and family names exactly as Fig A8 (e.g. `Fq2_b1qtr`, `WALK__theory_sticky_q`, `LADDER__aq__b0__q`, `YHAT_Q`).
- Planted constants are the paper's fold-5 values: β = 0.3141, γ = 0.2453, δ = 0.541, κ = 0.05 (Table A16, theory 10).

## Review Focus

1. Real IBES columns are often missing: evaluation on rows with NaN inputs must not raise; non-finite predictions are zero-filled and R² is computed on rows with finite target (tests in Tasks 4, 7).
2. Degenerate candidates (gate always on/off, constant prediction) must score R² = 0, not NaN or an exception (Task 7).
3. Short firm histories: an aggregator with fewer than 2 finite members in a row returns NaN for that row (Task 3).
4. Extreme values: `exp` overflow and near-zero denominators never produce ±inf (Task 3).
5. Thresholds on discrete-valued inputs (errors in whole cents): the gate-threshold grid uses unique quantiles so it never proposes duplicate cut points (Task 7).

---

### Task 1: Project scaffold and paper targets

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/theory_induction/__init__.py`, `evals/paper_targets.yaml`, `src/theory_induction/targets.py`
- Test: `tests/test_targets.py`

**Interfaces:**
- Produces: `load_targets(path: str | Path = DEFAULT_TARGETS) -> dict[str, Target]`; `Target(id: str, value: float, tol: float, source: str, description: str)`; `check(target_id: str, observed: float) -> bool` (|observed − value| ≤ tol).

- [ ] **Step 1:** uv project (`uv init --package`, Python 3.12), add deps, pytest marker `slow`; `.gitignore` excludes `external/`, `data/`, `results/`, `.venv/`, `*.parquet`.
- [ ] **Step 2: Write failing test** `test_targets_load`: loads YAML; asserts ids `D1_firm_quarters`, `K1_sticky`, `K2_all_five`, `K3_mhat`, `T1_bad_news_sticky`, `T5_all_ten`, `S2_rf_auc` exist; `targets["K1_sticky"].value == 0.183`; every target has `tol > 0` and a non-empty `source`; `check("K1_sticky", 0.19)` is True for tol 0.02.
- [ ] **Step 3:** Write `evals/paper_targets.yaml` from requirements §5 (all IDs D1–A3). Tolerances: counts ±5%; R² ±0.02 unless the paper gives a CI (then half-width ≥ CI half-width); coefficients ±25% relative.
- [ ] **Step 4:** Implement `targets.py`; run `uv run pytest tests/test_targets.py -v` → PASS.
- [ ] **Step 5:** Commit (only if the user has asked for commits).

### Task 2: Vocabulary

**Files:** Create `src/theory_induction/vocab.py`; Test `tests/test_vocab.py`

**Interfaces:**
- Produces: `Column(name, role, unit, lag, lag_unit, horizon)`; `Family(name, members: tuple[str, ...], kind: Literal["lag","horizon","machine"])`; `Vocabulary(columns: dict[str, Column], families: dict[str, Family])`; `quarterly_vocabulary() -> Vocabulary`.
- Roles (Table A9): `consensus_level, consensus_revision, analyst_count, dispersion, eps_level, forecast_error, ml_estimate, price, return, theory_revision`. Units: `eps, count, price, return`.

- [ ] **Step 1: Failing tests:** `len(v.columns) == 765`; `len(v.families) == 89`; `v.families["WALK__theory_sticky_q"].members[0] == "theory_sticky_q_b0qtr"` and length 13; `WALK__Fq2` = `Fq2_b1qtr…Fq2_b12qtr`; `LADDER__aq__b3__q == ("F_aq_q1_b3mo","F_aq_q2_b3mo","F_aq_q3_b3mo")`; `YHAT_Q` length 3; units: `numup_aq_q1_b0mo → count`, `ret_t_b1mo → return`, `prc_t_b1mo → price`, `fe_q_b1qtr → eps`; every family member is a column.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement generators from the Fig A8 placeholder ranges (requirements §1/Fig A8). **Step 4:** Run → PASS.

### Task 3: Operators and aggregators (Table A6)

**Files:** Create `src/theory_induction/ops.py`; Test `tests/test_ops.py`

**Interfaces:**
- Produces: elementwise `add, sub, mul, pdiv, gate, sign, abs_, square, exp_, log_, sgate(a, c, s), dead(a, c)`; aggregators on `F: ndarray (n, m)` newest-first: `agg_mean(F,k), agg_max(F,k), agg_min(F,k), agg_trend(F,k), agg_std(F,k), agg_range(F,k), agg_decay(F,c)`. All return float64 arrays, propagate NaN, never ±inf.

- [ ] **Step 1: Failing tests:** `pdiv(1, 1e-7) == 1` and `pdiv(1, 2) == 0.5`; `log_(0) == -10`, `log_(-3) == -10`; `gate(2,2) == 1`, `gate(1,2) == 0`; `sgate(x, c, 1e-9)` equals the hard gate away from c; `dead(0.003, 0.005) == 0`, `dead(-0.01, 0.005) == -0.005`; `exp_(1000)` is NaN (not inf); NaN in → NaN out for every elementwise op; `agg_std([[1,3]],2) == 1.0` (population); `agg_trend` on newest-first `[[3,2,1]]` with k=3 is `+1.0` (slope oldest→newest); `agg_decay([[1,2,4]], 0.5) == (1+1+1)/(1.75)`; `agg_decay(c=-0.5)` uses weights `[1,-0.5,-0.25]` over `|w|` sum 1.75; missing member dropped and renormalized: `agg_mean([[1,nan,3]],3) == 2`; row with < 2 finite members among first k → NaN (Review Focus 3); `agg_decay` clips |c| to 50; k is clipped to `[2, m]`.
- [ ] **Step 2–4:** FAIL → implement (numpy nan-aware reductions; trend via per-row OLS on available points) → PASS.

### Task 4: Expression parser and evaluator

**Files:** Create `src/theory_induction/expr.py`, `src/theory_induction/frame.py`; Test `tests/test_expr.py`

**Interfaces:**
- Consumes: `ops`, `Vocabulary`.
- Produces: `Frame(df: pd.DataFrame, vocab: Vocabulary)` with `.col(name) -> ndarray`, `.fam(name) -> ndarray (n, m)`, `.n`; `parse(src: str, vocab: Vocabulary) -> Expr`; `Expr.params -> list[str]` (`c\d+`, `k\d+`, in order of appearance), `Expr.columns`, `Expr.families`, `Expr.nodes -> int` (variables + families + operations, constants excluded), `Expr.render() -> str`; `evaluate(expr: Expr, frame: Frame, params: Mapping[str, float]) -> ndarray`.

- [ ] **Step 1: Failing tests:** parses `"agg_decay(WALK__theory_sticky_q, c=c1) * (1 + c2 * gate(-fe_q_b1qtr, c3))"` with params `["c1","c2","c3"]`, families `{"WALK__theory_sticky_q"}`, columns `{"fe_q_b1qtr"}`; `parse("foo + 1")` raises `UnknownName`; `parse("__import__('os')")` raises; `/` evaluates as `pdiv`; `agg_mean(WALK__ret_t, k=k1)` with `k1=2.7` uses k=3 (round); `nodes` of `"Fq2_b1qtr - fe_q_b1qtr"` is 3; `render()` round-trips through `parse`; evaluating on a frame with NaN inputs returns NaN rows without raising (Review Focus 1).
- [ ] **Step 2–4:** FAIL → implement with `ast.parse(mode="eval")` and a node whitelist → PASS.

### Task 5: Spines and genomes (Table A7)

**Files:** Create `src/theory_induction/spines.py`; Test `tests/test_spines.py`

**Interfaces:**
- Consumes: `parse`, `Vocabulary`.
- Produces: `Spine(name: str, slots: tuple[str, ...], template: str)` (slots `"v"`/`"A"`, template in grammar with `x1…`, `A1…`, `c1…`); `SPINES: dict[str, Spine]` (72); `AggFill(op: Literal["mean","max","min","trend","std","range","decay"], family: str)`; `Genome(spine: str, fills: tuple[str | AggFill, ...], unary: tuple[tuple[int, str], ...] = ())` with unary ops in `{"sign","abs","square","exp","log","dead"}`, `len(unary) <= 2`; `genome_to_expr(g: Genome, vocab) -> Expr` (renumbers constants so slot window/decay params and template constants are distinct).

- [ ] **Step 1: Failing tests:** `len(SPINES) == 72`; slot types for `damped_agg == ("A","v")`, `prod_ratio_gap_v == ("v","v","v","v")`, `gated_ratio_av_by_agg == ("A","A","v","v")`, `single_col == ("v",)`; `genome_to_expr(Genome("damped_agg", (AggFill("decay","WALK__theory_sticky_q"), "fe_q_b1qtr")))` has 4 params (decay c + c1..c3) and evaluates finitely on a synthetic frame; every spine with a random valid fill evaluates without ±inf; a genome with 3 unary ops raises `ValueError`.
- [ ] **Step 2–4:** FAIL → transcribe the 72 templates from Table A7 (page image) → PASS.

### Task 6: Synthetic planted panel

**Files:** Create `src/theory_induction/synth.py`; Test `tests/test_synth.py`

**Interfaces:**
- Consumes: `quarterly_vocabulary`.
- Produces: `PlantedSpec(beta=0.3141, gamma=0.2453, delta=0.541, kappa=0.05, ret_beta=0.0, noise_sd: float, mhat_noise_sd: float)`; `make_synthetic_panel(n_firms: int, n_quarters: int, spec: PlantedSpec, seed: int) -> pd.DataFrame` with `firm, t, fold, dF, mhat, signal` + all 765 vocabulary columns; `assign_folds(firms, seed, holdout=0.3, n_folds=5) -> ndarray`.
- Planted mean revision: `signal = beta*(1 + delta*1{fe_q_b1qtr <= -kappa})*decay_gamma(theory_sticky_q walk) + ret_beta*min(ret_t_b1..b3)*|Fq2_b1qtr|`; `dF = signal + noise`; `mhat = signal + mhat noise`.

- [ ] **Step 1: Failing tests:** column set ⊇ vocabulary; identities within firm: `theory_sticky_q_b1qtr[t] == theory_sticky_q_b0qtr[t-1]`, `theory_sticky_q_b0qtr == yhat_q_h1_b0qtr - Fq2_b1qtr`, `fe_q_b1qtr == EPS_quarter_b0qtr - Fq1_b1qtr`, `drev_aq_q2_b0mo == F_aq_q2_b0mo - F_aq_q2_b1mo`, `F_aq_q2_b0mo == Fq2_b1qtr`; `forecast_revision_q_b1qtr[t] == dF[t-1]`; `numest_*` are non-negative integers; `prc_t_*` > 0; fold shares ≈ 30% holdout and 5 equal folds by firm; same seed → identical frame; share of rows with `fe_q_b1qtr <= -0.05` in [0.15, 0.30] (paper: 21.4%).
- [ ] **Step 2–4:** FAIL → implement (per-firm AR(1) EPS, known Ê, consensus recursion, monthly paths, within-firm shifts for every lag ladder) → PASS.

### Task 7: Fitting and R² protocol

**Files:** Create `src/theory_induction/fit.py`; Test `tests/test_fit.py`

**Interfaces:**
- Consumes: `Expr`, `evaluate`, `Frame`.
- Produces: `r2(y, yhat) -> float`; `FitResult(params: dict[str, float], intercept: float, coefs: ndarray, r2: float)`; `fit_inner(exprs: list[Expr], frame, y, rows, *, mode: Literal["search","final"], seed: int) -> FitResult` (variable projection: OLS for intercept+coefs given inner params; integer `k` by grid 2…m; gate thresholds start from unique quantiles; decay c start grid {0, .25, .5, .75}; Nelder–Mead polish); `cv_r2(exprs, frame, y, folds, params, fit_folds=(1,2,3,4)) -> float` (rotate held-out fold, refit outer coefficients only, pool predictions); `eval_r2(exprs, frame, y, folds, train=(1,2,3,4), test=5, seed=0) -> FitResult` (inner + outer on train, R² on test); `firm_bootstrap(stat_fn, firms, n_draws=200, seed=0) -> tuple[float, float]` (95% CI); `residualize(y, preds: list[ndarray], rows) -> ndarray`.

- [ ] **Step 1: Failing tests:** on a 1,500-firm synthetic panel with `mhat_noise_sd` small, fitting `"agg_decay(WALK__theory_sticky_q, c=c1) * (1 + c2 * gate(-fe_q_b1qtr, c3))"` to `mhat` recovers γ within 0.05, δ (= c2) within 0.15, κ (= c3) within 0.02, β (= coef) within 0.03; `cv_r2 <= in-sample r2 + 1e-9`; a constant expression (`"gate(Fq2_b1qtr, 1e9)"`) gives `r2 == 0.0` without warnings (Review Focus 2); rows with NaN target are excluded (Review Focus 1); threshold grid on a whole-cent column has no duplicates (Review Focus 5); bootstrap CI contains the point estimate and is reproducible with the same seed; `residualize` output is orthogonal to the given predictions on `rows` (|corr| < 1e-8).
- [ ] **Step 2–4:** FAIL → implement → PASS.

### Task 8: Known and published theories as expressions

**Files:** Create `src/theory_induction/paper_theories.py`; Test `tests/test_paper_theories.py`

**Interfaces:**
- Produces: `KNOWN: dict[str, list[str]]` (fire, adaptive, sticky, diagnostic = [fire, diag], constant_gain) and `PUBLISHED: dict[str, str]` — the 10 Table A14 expressions in vocabulary terms (e.g. `"sticky_unless_bad_news": "agg_decay(WALK__theory_sticky_q, c=c1) * (1 + c2 * gate(-fe_q_b1qtr, c3))"`, `"worst_recent_return": "agg_min(WALK__ret_t, k=k1) * abs(Fq2_b1qtr)"`, `"stale_forecast_level": "F_aq_q1_b3mo"`, `"fixed_target_revision_momentum": "agg_mean(WALK__drev_aq_q2, k=k1)"`, …); `PUBLISHED_FOLD5: dict[str, dict[str, float]]` (Table A16 constants).

- [ ] **Step 1: Failing tests:** all 15 parse against the vocabulary and evaluate finitely on a synthetic frame; on a panel planted with `sticky_unless_bad_news`, `eval_r2` of that expression on fold 5 ≥ 0.95 × R² of the true `signal` against `dF`, and exceeds the plain `sticky` known theory.
- [ ] **Step 2–4:** FAIL → implement → PASS.

### Task 9: GA search with pluggable gate

**Files:** Create `src/theory_induction/gate.py`, `src/theory_induction/search.py`; Test `tests/test_search.py`

**Interfaces:**
- Consumes: `SPINES`, `Genome`, `genome_to_expr`, `fit_inner`, `cv_r2`.
- Produces: `BindabilityGate` protocol `p_bind(g: Genome, vocab) -> float`; `UnitsGate` (0 if a `-`/`+` combines slots of different units, else 1); `GAConfig(pop_size=120, n_generations=40, elite=30, n_immigrants=10, p_crossover=0.3, max_unary=2, row_subsample=20000, n_jobs=1, seed=0)`; `Candidate(genome, expr: str, r2_cv: float, p_bind: float, params: dict)`; `run_search(frame, target, folds, vocab, gate, config, columns: Sequence[str] | None = None, families: Sequence[str] | None = None) -> SearchResult(frontier: list[Candidate], best: Candidate, history: list[float])`.

- [ ] **Step 1: Failing tests:** mutation and crossover always return valid genomes (slot types respected, ≤ 2 unary); crossover only pairs same-spine parents; `UnitsGate` gives 0 for `gap_vv(prc_t_b1mo, numup_aq_q1_b0mo)` and 1 for `gap_vv(Fq1_b1qtr, EPS_quarter_b0qtr)`; history is non-decreasing; same seed → same best; **recovery (restricted vocabulary of ~40 columns/10 families including the planted ones, 25 generations):** best `r2_cv` ≥ 0.95 × R²(signal vs mhat) and best genome uses `WALK__theory_sticky_q` plus `fe_q_b1qtr` or `theory_adaptive_q_b0qtr`. Mark a full-vocabulary recovery test `slow`.
- [ ] **Step 2–4:** FAIL → implement (cache by rendered expression; search-mode fits) → PASS.

### Task 10: Synthetic multi-round experiment

**Files:** Create `scripts/run_synthetic_experiment.py`; Test `tests/test_experiment.py`

**Interfaces:**
- Consumes: everything above.
- Produces: CLI `--firms --quarters --rounds --generations --seed --out`; each round searches the residual of `mhat` on earlier theories (`residualize`), records the best candidate, then all found theories are scored on fold 5 with `eval_r2` against `dF` alongside the 5 known theories and the true `signal`; writes `report.json` and prints a table.

- [ ] **Step 1: Failing test** (`slow`): with `ret_beta = 0.52`, 2 rounds find the sticky-family term then a `WALK__ret_t` term; joint fold-5 R² of found theories ≥ 0.9 × R² of `signal`.
- [ ] **Step 2–4:** FAIL → implement → PASS; run the CLI on a 2,000-firm panel and save the report under `results/synthetic/`.
