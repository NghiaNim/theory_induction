# Real-data pipeline: from the WRDS pull to Figure 11

Set 2026-12-05 under the user's goal "replicate the full pipeline to get our own version of Figure 11" (the goal
directive says to proceed without pausing for approval; judgment calls go to `docs/replication/decisions.md`).

## Intent

Figure 11 is the out-of-sample R² on ΔF (fold 5, coefficients fit on folds 1–4, 200-draw firm bootstrap on fold 5)
of the five known theories, their combination, and ten induced theories. Getting there needs every real-data stage
of the paper, in this order; each stage gets its evals before its code (CLAUDE.md), and each stage's output is
checked against a paper number before the next stage trusts it.

| # | Stage | Output | First check against the paper |
|---|---|---|---|
| 1 | **Panel build** (this document, in full) | firm-quarter rows: keys, target, folds, the 661 non-ML vocabulary columns | D1–D4 (Table A2, §2.1) |
| 2 | **Ê** (forecast-blind ML forecast of EPS, out of fold) | `yhat_q_h{1,2,3}_b{0..12}qtr`, then the 65 `theory_*` columns | known theories K1, K2 (Fig 1) |
| 3 | **Frozen published theories** refit on our fold 5 | a Figure 11 with the paper's own ten theories | T1, T2 (Fig 11, Table A14) |
| 4 | **m̂** (out-of-fold black box on ΔF) | `mhat` on folds 1–5 | K3 0.402, K4 0.579, S1 0.472 |
| 5 | **Bindability gate**: LLM proposer/binder (OpenRouter) on Fig A4/A5 prompts, then the RF proxy p̂_bind trained on LLM labels | `gate.py` with an RF gate | S2 (AUC 0.959) |
| 6 | **Induction rounds** on real data: search (adopted 500 × 3 budget) under the RF gate, LLM projection, selection, marginal R² rounds (§4.7) | ten induced theories | T5, T6 |
| 7 | **Figure 11** (and Fig 12–14 from the same fits) | `results/figures/figure11.{png,json}` | T1–T7 |

Stage 3 gives a real Figure 11 early (the paper's theories on our data), which validates stages 1–2 before any
money is spent on LLM calls. The portability loop (§4.6) changes the theories' descriptions, not their R², so it
comes after Figure 11.

## Stage 1: the panel build

Spec for `src/theory_induction/panel.py` and `scripts/build_panel.py`. Sources: Table A1 (and its notes), Table A2,
§2.1 fn 3, Fig A8 (column definitions), §A.2 (split); ZZL conventions (`external/zzl2025`, read only) where the paper
is silent.

### Inputs (raw parquet as pulled; every date column is text)

`ibes.statsumu_epsus` (monthly consensus summaries, unadjusted), `ibes.actu_epsus` (actuals, unadjusted),
`crsp.msf` (monthly returns, prices, `cfacshr`/`cfacpr`), `crsp.msenames` (share and exchange codes),
`wrdsapps_link_crsp_ibes.ibcrsphist` (IBES ticker → PERMNO). Filters: `measure == 'EPS'`, `usfirm == 1`, USD
(`curcode` for estimates, `curr_act` for actuals, when present). Quarterly consensus = `fpi` 6–9 (Q1–Q4), annual =
`fpi` 1–2 (FY1–FY2). Quarterly actuals `pdicity == 'QTR'`, annual `'ANN'`; one per (ticker, pends): the earliest
`anndats`.

### Rows and clocks

- **Statement date** S_t of announced quarter t (fn 3): the ticker's snapshots (distinct `statpers` with a
  quarterly consensus) strictly after A_t = anndats(t) and strictly before the ticker's next quarterly announcement
  (A_t + 92 days if there is none); S_t is the second of them, the first if only one exists; no snapshot, no row.
- **Base rows**: one per (ticker, quarter with a statement date), ordered by S_t. Quarter lags walk these rows
  (Table A1 notes: "quarter steps walk the firm's previous statement dates"), whatever the calendar gap.
- **Year slots**: the rows strictly before t whose quarter is the last quarter of a fiscal year the ticker
  reports an annual actual for (`pends` equal to an annual `pends`); slot N is the N-th most recent.
- **Fixed-target anchor**: S_{t−1}, the previous row's statement date. Targets fixed at the anchor: q1/q2/q3 = the
  `fpedats` of fpi 6/7/8 there, y1/y2 = of fpi 1/2. `b<N>mo` = the ticker's snapshot in the calendar month N months
  before the anchor's month, matched on (quarterly or annual, `fpedats`).
- **Market months**: `b<N>mo` for returns and prices = N calendar months before S_t's month (fundamentals run up to
  the month before F_t).

### Target and keys

F_t[Y_{t+1}] = `meanest` of fpi 6 at S_t; its `fpedats` is the target period. F_{t−1}[Y_{t+1}] = `meanest` at
S_{t−1} with the same quarterly `fpedats` (matched on `fpedats`, not fpi). ΔF = F_t − F_{t−1}. Y_{t+1}, Y_{t+2},
Y_{t+3} = quarterly actuals for the `fpedats` of fpi 6, 7, 8 at S_t (Ê's targets). `numest_t` = `numest` of fpi 6
at S_t.

### Share basis

Every per-share value in row t is on the share basis of S_t's month: a value observed in month d (a consensus at
its `statpers`, an actual at its `anndats`, a price in its month) is multiplied by f(S_t)/f(d), with f = CRSP
`cfacshr` for EPS-type values and `cfacpr` for prices, of the row's PERMNO; a missing factor counts as 1. This is
ZZL's `EPS × cfacshr(statpers)/cfacshr(ann)` applied to every column.

### Winsorization (Table A2 notes)

Revised 2026-12-05 after the first real build (see `decisions.md`): winsorizing each raw series in its own month and
then converting lagged values to the row's share basis let large reverse splits put converted values far outside the
cross-section (ΔF SD 1.25 vs the paper's 0.16; R² of F_t on F_{t−1} 0.21 vs 0.924). Column-level winsorization
reproduces the paper (0.172 and 0.930 on the same rows).

Every value column of the panel, after conversion to the row's basis, is winsorized at 1%/99% within the row's
statement month: the bounds are pandas' default (linear) quantiles over the in-panel rows of that month and apply to
every base row of that month. This covers `F_t`, `F_prev`, `Y_next*`, and every non-count vocabulary column (levels,
disagreement statistics, revisions, errors, prices, returns). Not winsorized: ΔF (= winsorized `F_t` − winsorized
`F_prev`, "not winsorized again"), the counts (`numest`, `numup`, `numdown`, `numest_t`), keys, `cfacshr`, `mcap`.
Raw series are not winsorized before conversion (one winsorization only).

### Columns (Fig A8; row t, after conversion to the row's basis)

Rolling, quarter clock: `Fq<h>_b<N>qtr` = fpi 5+h `meanest` at row t−N; `forecast_revision_q_b<N>qtr` = ΔF of row
t−N; `EPS_quarter_b<N>qtr` = actual of row t−N's quarter; `fe_q_b<N>qtr` = actual of row t−N+1's quarter minus fpi-6
`meanest` at row t−N, when that consensus targeted that quarter (else missing). `EPS_quarter_b<N>yr` = the actual of
the quarter whose `pends` is 12N months before quarter t's (same fiscal quarter N years earlier).

Annual clock: `Fy<h>_b<N>yr` = fpi h `meanest` at slot N; `forecast_revision_y_b<N>yr` = FY1 at slot N minus the
annual consensus for the same `fpedats` at slot N+1; `EPS_annual_b<N>yr` = the N-th previous fiscal year's actual
before the latest one announced before S_t (N = 0: that latest one); `fe_y_b<N>yr` = the actual of fiscal year
`EPS_annual_b<N−1>yr` minus the FY1 consensus for it at the slot where it was FY1 (the report row of the fiscal year
before), when the `fpedats` match.

Fixed target, monthly (anchor S_{t−1}): `F_aq_<hz>_b<N>mo` (`meanest`), `stdev_aq_…`, `range_aq_…` (highest −
lowest), `meanmed_aq_…` (meanest − medest), `numest_aq_…`, `numup_aq_…`, `numdown_aq_…`; `drev_aq_<hz>_b<N>mo` =
`F_aq_<hz>_b<N>mo − F_aq_<hz>_b<N+1>mo`.

Market: `ret_t_b<N>mo` = CRSP `ret`; `prc_t_b<N>mo` = |`prc`| (converted with `cfacpr`).

The 39 `yhat_*` and 65 `theory_*` columns come from stage 2.

### Sample and folds

A row is in the panel when S_t falls in 1984-01-01 … 2024-12-31, an `ibcrsphist` link covers S_t (lowest `score`
wins), `msenames` at S_t has `shrcd` 10/11 and `exchcd` 1–3 (ZZL), and F_t[Y_{t+1}] and Y_{t+1} exist. Out-of-panel
rows stay in the output (later stages lag over them) with `in_panel = False`.

Folds (§A.2): over panel firms, 30% at random to the holdout (fold 0), the rest to folds 1–5 stratified by coverage
(number of panel rows) and size (median market cap = |prc| × shrout over its rows' months before S_t): quintiles
over the non-holdout firms by `rank(method="first")`, 25 cells; firms sorted by (cell, seeded random key) and dealt
to folds 1, 2, …, 5, 1, … consecutively down the whole list, so folds and cells are balanced to ±1. Fixed seed. Non-panel firms get fold −1. **Fold 0 is never read by
any later stage.**

### Interfaces

```python
@dataclass(frozen=True)
class PanelConfig:
    start: str = "1984-01-01"; end: str = "2024-12-31"
    winsor: tuple[float, float] | None = (0.01, 0.99)
    fold_seed: int = 0; holdout: float = 0.3; n_folds: int = 5

RAW_TABLES: tuple[str, ...]          # the five table names above
read_raw(raw_dir, tables=RAW_TABLES) -> dict[str, pd.DataFrame]   # concat <dir>/<table>/*.parquet, as stored
build_panel(raw: dict[str, pd.DataFrame], cfg=PanelConfig()) -> pd.DataFrame
assign_folds_stratified(coverage, size, seed, holdout=0.3, n_folds=5) -> np.ndarray   # per firm
winsorize_by(values: pd.Series, groups: pd.Series, lower: float, upper: float) -> pd.Series
panel_summary(panel) -> dict[str, float]   # D1-D4 keys of evals/paper_targets.yaml, on in_panel rows
```

Output columns: `ticker, permno, pends, anndats, stmt, target_pends, target_pends2, target_pends3, cfacshr,
in_panel, fold, F_t, F_prev, dF, Y_next, Y_next2, Y_next3, numest_t, mcap` (`target_pends2/3` = `fpedats` of fpi 7/8
at S_t; `cfacshr` = the row's own factor f(S_t), 1 if missing), then every non-ML vocabulary column, float32. `scripts/build_panel.py --raw DIR
--out FILE` writes the parquet plus `summary.json` in the same directory (`panel_summary` + row counts); `jobs/panel.sbatch` runs it on
Sherlock from the scratch copy of the raw data.

### Evals

`tests/raw_fixture.py` builds raw tables by hand (text dates, unadjusted values, a 2:1 split, a non-common share
class, missing snapshots, filler firms for winsorization) whose correct panel values follow from simple formulas;
`tests/test_panel.py` checks each rule above against them. On the cluster: D1–D4 within tolerance
(`targets.check`), or a recorded explanation of the gap before stage 2 starts.

### Approaches considered

Build on ZZL's notebooks (rejected: never executed per project rules, end in 2019, drop the dispersion fields, and
are not forecast-blind); one wide SQL build on WRDS (rejected: the raw pull is done and WRDS compute has no LLM
access later); a pandas build over the raw parquet (chosen: testable on fixtures, runs on one Sherlock node).

## Stage 2: fundamentals, Ê, and the theory columns

Spec for `src/theory_induction/fundamentals.py`, `src/theory_induction/yhat.py`, `src/theory_induction/known.py`
and `scripts/build_theories.py`. Sources: Table A1 (fundamentals rows), Table A3 and §A.5 (theories, fn 40: Ê out of
fold), §2.2 (Fig 1 protocol).

### Fundamentals (`fundamentals.py`)

`wrdsapps_finratio.firm_ratio` (monthly by PERMNO, `public_date` = month end): every numeric column except the
identifiers (`gvkey, permno, adate, qdate, public_date, ticker, cusip`) and the two forward PEG ratios
(`peg_1yrforward, peg_ltgforward`), which embed analyst forecasts and would leak the revision window. Each ratio is
winsorized 1/99 within `public_date` month, then read at lags N ∈ {1, …, 12} months before S_t's month (stage 2b; the first build used {1, 2, 3, 6, 12})
(fundamentals run up to the month before F_t): columns `fr_<name>_b<N>mo`, float32. Ratios carry no share basis.
This is our stand-in for Table A1's 99 fundamentals × 3 clocks (a replication choice: the firm-ratio suite at five
monthly lags; no per-share reconstructions, no quarterly/annual clocks).

### Ê (`yhat.py`)

- Features (forecast-blind; Fig A8 "machine (forecast-blind) expectation"): announced EPS (`EPS_quarter_*`,
  `EPS_annual_*`), market (`ret_t_*`, `prc_t_*`, `mcap`), fundamentals (`fr_*`), and the fiscal quarter of `pends`
  (`fqtr`, 1–4). Nothing that contains a consensus, a forecast error, a revision, a disagreement statistic or a
  count of analysts, and no target.
- Targets: `Y_next`, `Y_next2`, `Y_next3` (h1, h2, h3), on each row's basis.
- Out of fold (fn 40): for i in 1..5, a model trained on all rows of firms in folds {1..5} \ {i} with a finite
  target predicts every row of fold-i firms. Rows of fold 0 (holdout) and −1 are never used and get NaN.
- Model (a replication choice; the paper does not say): scikit-learn `HistGradientBoostingRegressor`
  (squared error, learning rate 0.05, up to 1,000 iterations with early stopping on a 10% validation split, 30
  rounds patience, 63 leaves, min 100 rows per leaf, L2 1.0, `random_state=seed`). One model per horizon and fold.
  `fit_oof(X, y, folds, make_model)` calls `make_model()` once per fold and passes it DataFrame slices of X; a fold
  with no rows to predict or nothing to train on is skipped (its rows stay NaN).
- Lag columns: `yhat_q_h<j>_b<N>qtr` at row t = Ê_hj of row t−N (row walk) × cfacshr(t)/cfacshr(t−N).

### Theory columns (`yhat.py`; Table A3 "Estimated")

Write Ê_r[T] for row r's Ê of target period T: Ê_hj(r) where `target_pends{,2,3}`(r) == T, else missing, on row r's
basis. Quantities at row r, converted to row t's basis (× cfacshr(t)/cfacshr(r)) for `b<N>qtr`, r = t−N:
- FIRE(r) = Ê_r[T1(r)] − Ê_{r−1}[T1(r)], with T1(r) = `target_pends`(r).
- sticky(r) = Ê_r[T1(r)] − `F_prev`(r).
- adaptive(r) = `fe_q_b1qtr`(r) (Y_r − F_{r−1}[Y_r]).
- diagnostic(r) = FIRE(r) − (Ê_{r−1}[T1(r)] − Ê_{r−2}[T1(r)]) (the diagnostic-only part, β4 of §A.5).
- constant_gain(r): γ = 1 (the paper's fitted gain). Adjusted EPS Ya(r) = `EPS_quarter_b0qtr`(r)/cfacshr(r); pairs
  (Ya(s−1), Ya(s)) of consecutive rows whose quarters are consecutive fiscal quarters; (a_r, b_r) = OLS of the
  second on the first over the pairs with s ≤ r (at least 2 pairs and non-zero variance, else missing);
  F^CG(r) = a_r + b_r Ya(r), F^CG_prev(r) = a_{r−1}(1 + b_{r−1}) + b_{r−1}² Ya(r−1); revision = (F^CG(r) −
  F^CG_prev(r)) × cfacshr(r), winsorized at the 1st/99th percentiles of its fold 1–5 values (Table A3 note).
Functions take rows in any order (grouped by ticker, ordered by `stmt`) and return frames aligned to the input index.

### Known theories (`known.py`; Fig 1 protocol)

Each known theory (`paper_theories.KNOWN`) and all five together (`ALL_FIVE`) as a linear regression of ΔF with an
intercept on its terms (missing terms zero-filled, Table A4). `pooled_cv_r2`: rotating 5-fold over folds 1–5 (fit
on four folds, predict the fifth), R² of the pooled out-of-fold predictions over all fold 1–5 rows with a finite
target (Fig 1, K1/K2). `fold5_r2`: fit on folds 1–4, R² on fold 5 (Fig 11's protocol).

### Script and job

`scripts/build_theories.py --panel P --raw DIR --out FILE`: fundamentals, Ê (3 horizons × 5 folds), yhat and theory
columns, writes the completed panel (all 765 vocabulary columns plus the `fr_*` features) and `known.json` (each known
theory and all five: pooled CV and fold-5 R², with `targets.check` verdicts for K1/K2). Empty folds are skipped and an R² that can't be computed is written as null, so small
inputs (the test fixture) still run end to end. `jobs/theories.sbatch` runs it
on one node with OpenMP threads for the boosting.

## Stages 3 and 7: scoring theories and drawing Figure 11

Spec for `src/theory_induction/figure.py` and `scripts/figure11.py`. Source: Fig 11 notes (coefficients and inner
constants fit on folds 1–4, R² on fold 5, 95% CI from a 200-draw firm bootstrap of fold 5), Fig 1 (the dashed
"five known theories" line), §5.1 (best induced vs sticky: difference, 95% CI, p).

- `score_theories(theories, frame, y, folds, firms, vocab, n_draws=200, seed=0) -> list[TheoryScore]`.
  `theories` maps a display name to `{"group": "known" | "induced" | "combined", "exprs": [str, ...],
  "init": {...} (optional), "params": {...} (optional, fixed inner constants)}`. Each is `fit.eval_r2` (folds 1–4 →
  fold 5); `TheoryScore(name, group, r2, ci, params, test_rows, pred)`, CI = `fit.firm_bootstrap` over the fold-5
  test rows of R²(y, pred) with the predictions fixed.
- `paired_bootstrap(a, b, y, firms, n_draws=200, seed=0) -> PairedResult(diff, ci, p, draws)`: the same firm
  resample applied to both theories' fold-5 predictions (they must share `test_rows`); `diff = a.r2 − b.r2`;
  CI = 2.5/97.5 percentiles of the draws; p = 2(1 − Φ(|diff| / sd(draws))) (normal approximation; 1.0 if sd = 0).
- `write_figure11(scores, path)`: `path.png` (bars sorted by R², black = known, orange = induced, CI whiskers, the
  "combined" score as a dashed horizontal line, axis "R² for forecast revision") and `path.json`
  (`{"bars": [{"name", "group", "r2", "ci", "params"}...] ascending, "five_known_combined": r2}`). matplotlib, Agg.
- `scripts/figure11.py --panel FILE --out DIR [--theories FILE] [--published]`: loads the completed panel, scores the
  five known theories, their combination, and either the paper's ten published theories (`--published`: stage 3,
  inner constants refit on folds 1–4 from Table A16 starting values) or the induced theories in a JSON file
  (stage 7), on `in_panel` rows with folds 1–5 and finite ΔF, zero-filled (`Frame(..., fill_missing=0.0)`); writes
  the figure, the best-induced-vs-sticky paired test, and each R² with its `targets.check` verdict where a target
  exists (T1, T2, K-series on fold 5).

## Stage 5a: the LLM client and the proposer/binder check

Spec for `src/theory_induction/llm.py` and `src/theory_induction/binding.py`. Sources: §4.5, §C.3 (proposer →
binder; f is bindable if a returned class has the same shape and the same set of variables, constants and variable
order free), Figs A4/A5 (prompt cores), Fig A8 Panel A (quarterly context).

**Prompts** live outside the public repo: `data/prompts/{binder_core,proposer_core,context_quarterly}.txt`
(git-ignored), extracted from the paper's text (pypdf; page markers and page numbers removed, ligatures and
typographic quotes/dashes transliterated to ASCII, as the paper's own note says it did). System prompt = core +
blank line + context ("Assemble as: this core + one DOMAIN CONTEXT block").

**LLM** (a replication choice; the paper does not name its model): OpenRouter `anthropic/claude-sonnet-5.5`,
temperature 0.3, up to 4,096 output tokens. The system prompt is marked for prompt caching.

`llm.py`:
- `LLMConfig(model, temperature, max_tokens, budget_usd=5.0, max_retries=5, in_price_per_m=2.0,
  out_price_per_m=10.0)`; `LLMClient(cfg, api_key, cache_dir, transport=None, sleep=time.sleep)`;
  `complete(system, user) -> str`. Body: `model`, `messages` (system content as one text part with
  `cache_control: {"type": "ephemeral"}`, then the user message), `temperature`, `max_tokens`,
  `usage: {"include": true}`; header `Authorization: Bearer <key>`. `transport(headers, body) -> response dict`;
  the default POSTs to `https://openrouter.ai/api/v1/chat/completions` with urllib and raises `TransientHTTPError`
  on 429/5xx or a connection error.
- Disk cache: one JSON file per sha256 of `{model, temperature, max_tokens, system, user}` (sorted keys) in
  `cache_dir`; a hit costs nothing and never calls the transport. Counters: `calls`, `cache_hits`, `spent_usd`.
- Cost of a call: `usage.cost` when present, else `prompt_tokens × in_price + completion_tokens × out_price`
  (per million). Budget: before any transport call, `spent_usd >= budget_usd` raises `BudgetExceeded`.
- Retries: on `TransientHTTPError`, `sleep(min(60, 2 ** attempt))` (attempt 0, 1, …) and retry, at most
  `max_retries` times, then re-raise.
- `load_api_key(env_file=".env", var="OPEN_ROUTER_KEY")`: the environment variable if set, else that one line of
  the file; never reads, returns or logs any other variable (the file also holds passwords).
- `parse_json_object(text) -> dict`: the first JSON object in the text (tolerates code fences and surrounding prose);
  `ValueError` if none.

`binding.py`:
- `Prompts(binder, proposer)` (full system prompts); `load_prompts(prompt_dir, context="quarterly")`.
- `propose(client, prompts, expr_text, fitted_coef) -> list[Mechanism(theory_id, ladder)]`; user message =
  `json.dumps({"expression": expr_text, "fitted_residual_coefficient": round(fitted_coef, 4)})`; malformed output → [].
- `bind(client, prompts, description) -> str | None`; user message = `json.dumps({"description": description})`;
  `{"expr": null}` or malformed output → None.
- `shape_key(expr) -> str`: the tree with every column/family → `v`, every constant (numbers, wildcards, `k=`/`c=`
  arguments) → `c`, and the two operands of each `+` and `*` in sorted order. `variables(expr)` = its columns ∪
  families. `same_class(f, g)` = equal shape keys and equal variable sets.
- `check_bindable(client, prompts, f, f_text, fitted_coef, vocab) -> BindResult(bindable, pairs)`: one proposer
  call; one binder call per rung of every mechanism; each `BoundPair(theory_id, description, expr_text, expr,
  match)` (`expr` None when the binder returned null or text that does not parse in `vocab`); bindable = any match.

**Secrets**: `scripts/sherlock secrets` sends only allow-listed keys (`OPEN_ROUTER_KEY`) from `.env`, never the
passwords the file also holds; it refuses (non-zero exit, nothing written) when no allow-listed key is present, and
prints the key names it sent, never values.

## Stage 4: the black box m̂

Spec for `src/theory_induction/mhat.py` and `scripts/build_mhat.py`. Source: §2.2, §A.4 (stacked ensemble,
rotating 5-fold CV over folds 1–5, NNLS stack; inputs: fundamentals dated t or earlier, forecast information dated
t−1 or earlier), Fig A2, Fig A10.

- Features (`mhat_feature_columns(columns)`): every non-machine vocabulary column (all consensus, disagreement and
  revision readings stop at F_{t−1}; realized EPS and errors resolve by F_t; market data stop the month before F_t),
  the `fr_*` fundamentals, `mcap`, `fqtr`. Never: `F_t`, `dF`, `Y_next*`, `numest_t` (time-t forecast
  information), `yhat_*`/`theory_*` (Table A1 has no Ê), keys, dates, `fold`, `in_panel`, `cfacshr`.
- Rows: m̂ is defined on panel rows of folds 1–5 with a finite ΔF (the rows every R² is scored on) and NaN elsewhere.
- Base models (a replication choice standing in for the paper's 24 GBT/NN/sequence models): three scikit-learn
  `HistGradientBoostingRegressor` configurations, `MHAT_MODELS` = {"hgb_fast": lr 0.1, 255 leaves, min 200 per
  leaf; "hgb_deep": lr 0.05, 127 leaves, min 100 per leaf, L2 1.0; "hgb_shallow": lr 0.05, 31 leaves, min 50 per
  leaf}, each with up to 2,000 iterations, early stopping on 10% (patience 50), `random_state=seed`. Each is fit
  out of fold with `yhat.fit_oof` (rotating over folds 1–5).
- Stack: `nnls_stack(P, y) -> weights` (scipy `nnls`, no intercept) on the pooled out-of-fold predictions; m̂ =
  P @ weights.
- `mhat_report(panel, mhat, base_preds)`: K3 = R² of m̂ on ΔF (pooled folds 1–5), each base model's R², K4 = the
  five known theories combined against m̂ (`known.pooled_cv_r2` with y = m̂), S1 = sticky against m̂ with rotating
  CV inside folds 1–4 (the search's R̂²_m̂), with `targets.check` verdicts.
- `scripts/build_mhat.py --panel FILE --out FILE`: writes the panel with an `mhat` column and `mhat_report.json`
  beside it. `jobs/mhat.sbatch`: one node, 16 cores, OpenMP threads.

## Stage 5b: labels and the random-forest proxy p̂_bind

Spec for `src/theory_induction/labels.py`, `src/theory_induction/rf_gate.py`, `scripts/label_fills.py`,
`scripts/train_gate.py`. Sources: §C.3 (sampling, labels incl. bound-back f′, the calibrated forest), Tables A8–A10.

**Features** (`rf_gate.fill_features(genome, vocab) -> np.ndarray`, names in `FEATURE_NAMES`, 131 = Table A9 Panel
A). A slot's variable is its column, or for an aggregate slot its family (role, unit and lag of the family's newest
member). In order:
- `role:<r>` for r in `vocab.ROLES` (10): slots of that role. `unit:<u>` for u in `vocab.UNITS` (4).
- `recency:lag0`, `recency:lag1_3`, `recency:lag4plus`, `recency:nolag` (4): slots by the variable's newest lag
  (`Column.lag`; `nolag` only for a variable without one).
- `family_kind:lag`, `family_kind:horizon`, `family_kind:machine` (3): aggregate slots by `Family.kind`.
- `family_hash:<b>` (16): aggregate slots by `zlib.crc32(family name) % 16`; `column_hash:<b>` (32): column slots
  by `zlib.crc32(column name) % 32`.
- `pair:<a>|<b>` (55): unordered role pairs including a role with itself, a ≤ b in `ROLES` order; value = pairs of
  slots (i < j) with those roles.
- `n_slots`, `n_ordered_family_slots` (aggregate slots), `n_unordered_family_slots` (0: every family is ordered),
  `same_unit` (1 if all slots share a unit), `n_units`, `n_roles`, `units_precheck` (1 if `gate.UnitsGate` says the
  fill mixes units).

**Forest**: `train_rf_gate(X, y, seed=0, holdout=0.1) -> (RFGate, report)`: a seeded random held-out split
(`round(holdout × n)` rows), `CalibratedClassifierCV(RandomForestClassifier(n_estimators=500, random_state=seed,
n_jobs=-1), method="sigmoid", cv=5)` fit on the rest; report `n_train, n_heldout, positive_rate, train_auc,
train_accuracy, heldout_auc, heldout_accuracy` (accuracy at 0.5). `RFGate.p_bind(genome, vocab)`: 1.0 for the
single-slot spines (`single_col`, `single_agg`: "automatically deemed bindable"), else the calibrated probability
of label 1. `RFGate.save(path)` / `RFGate.load(path)` (pickle). Held-out share 10% (the paper's 60 of 5,313 is too
few to read an AUC from; a replication choice).

**Labels** (`labels.py`):
- `sample_genomes(rng, vocab, n, columns=None, families=None, p_unary=0.15)`: a spine uniformly from the 72, slots
  filled at random (`spines.random_genome`), at most two unary operations.
- `render_with_params(expr, params) -> str`: the expression with fitted numbers in place of its wildcards.
- `genome_from_expr(expr, vocab) -> Genome | None`: the spine-and-fill reading of a binder expression: unify with
  each spine template, `+` and `*` commutative, any column or aggregate of a family in a slot, at most two unary
  operations (`spines.UNARY_OPS`) wrapping slot terms; None if no spine fits.
- `label_genome(genome, client, prompts, vocab, fit_fn) -> list[LabeledExample(genome, label, source, ...)]`:
  single-slot spines → one example, label 1, source `single_slot`, no LLM call. Otherwise `fit_fn(expr) ->
  (params, fitted_coef)` (in production: constants fit against m̂ on folds 1–4, the coefficient from the joint
  regression), `binding.check_bindable` on the expression rendered with those numbers → the sampled example (label =
  bindable, source `sampled`), then one `bound_back` example (label 1) per distinct bound-back genome that maps onto
  a spine and is not in the sampled genome's class.
- `scripts/label_fills.py`: samples genomes from the admitted vocabulary, labels them with a thread pool (LLM calls
  are I/O-bound), appends each fill's examples to a JSONL as it finishes (a rerun skips done fills; the LLM disk
  cache makes repeats free), stops cleanly at the budget. `scripts/train_gate.py --labels FILE --out gate.pkl`:
  features, forest, `gate_report.json` with the S2 check.

## Stage 6: induction rounds on real data

Spec for `src/theory_induction/induction.py` and `scripts/run_induction.py`. Sources: §4.5–4.7 (search under the
gate, marginal R² rounds), §C.4 (projection of the Pareto frontier, selection), fn 26 (some rounds keep two
theories; the last round reruns earlier rounds under new seeds).

- `InductionConfig(rounds=10, restarts=3, ga=GAConfig(pop_size=60, n_generations=500, elite=20, n_immigrants=8,
  row_subsample=8000, n_jobs=8), select_tol=0.001, min_gain=0.001, frontier_max=20, seed=0)`: the adopted
  500 × 3 budget per round.
- `residual_coefficient(expr, params, frame, target, folds, controls) -> float`: the coefficient on f in the OLS of
  the target on [1, f, controls] over fold 1–4 rows with a finite target (the proposer's
  `fitted_residual_coefficient`, "with controls partialled out").
- `marginal_r2(exprs, frame, target, folds, controls, init=None) -> (params, r2)`: inner constants by
  `fit.fit_inner` (final mode) on folds 1–4 with the controls, then `fit.cv_r2` with the controls minus `cv_r2` of
  the controls alone (0 without controls): the search's objective, refit.
- `project(frontier, client, prompts, frame, target, folds, vocab, controls, max_n) -> list[ProjectedPair]`: the
  frontier candidates in descending R̂², at most `max_n`; each rendered with its fitted constants and sent through
  `binding.check_bindable` with its residual coefficient; every bound expression that parses becomes
  `ProjectedPair(description, theory_id, expr_text, params, r2_marginal, nodes, source_expr)` with constants refit
  by `marginal_r2` (C.4: "refitting the constants then gives the bindable functions that come back").
- `select(pairs, tol) -> ProjectedPair | None`: the highest marginal R²; among pairs within `tol` of it, the fewest
  nodes; the first on ties. This automates the researcher's choice ("pick the highest-scoring pair … or prefer a
  much simpler one at nearly the same fit"); a replication choice. One theory per round.
- `run_induction(cfg, frame, target, folds, vocab, gate, client, prompts, out_dir, columns=None, families=None)
  -> list[Theory]`: round r: controls = the found theories' predictions (their expressions at their constants, on
  all rows); `search.run_search_restarts` with seeds `cfg.seed + 100 r + k`, k < restarts, under `gate`; `project`;
  `select`; stop when nothing is selected or its marginal R² < `min_gain`. After each round it writes
  `out_dir/round_<r>.json` (frontier, all projected pairs, the selection) and `out_dir/theories.json` (a list of
  `{"name", "exprs", "init", "description", "round", "r2_marginal"}`, the format `scripts/figure11.py --theories`
  reads); an existing `round_<r>.json` is loaded instead of rerun (resume after a time-out).
- `scripts/run_induction.py --panel FILE --gate gate.pkl --prompts DIR --out DIR [--rounds] [--budget USD]
  [--jobs N]`: search on folds 1–4 against `mhat`, vocabulary restricted to admitted columns (Table A4: non-missing
  on ≥ 50% of the scored rows), zero-filled; `jobs/induction.sbatch`.

## Stage 2b: Table A1 lag-window features

Table A1 counts, for every "rich" variable with lag depth L, its L lags plus "a trend and a volatility over every
window k = 2…L" (its notes: "no constructed features beyond per-variable trend and volatility over the lag windows").
The first build had neither the windows nor more than five monthly lags of fundamentals. Added, as columns of the
completed panel (stage 2 output) that Ê and m̂ both use:

- `fundamentals.FR_LAGS` = 1…12 (Table A1: fundamentals, monthly clock, 12 months).
- `windows.window_features(M, prefix) -> dict[str, np.ndarray]`: M is (n, L), newest first; for k = 2…L,
  `{prefix}_trend{k}` = `ops.agg_trend(M, k)` and `{prefix}_vol{k}` = `ops.agg_std(M, k)` (Table A6 semantics,
  float32).
- `windows.eps_windows(panel) -> DataFrame` (54 columns): `win_epsq_*` over `EPS_quarter_b0…b12qtr` (L = 13),
  `win_epsy_*` over `EPS_quarter_b1…b8yr` (L = 8), `win_epsa_*` over `EPS_annual_b0…b8yr` (L = 9).
- `windows.fundamental_windows(fund) -> DataFrame`: for every ratio `fr_<r>` with columns `fr_<r>_b1mo…b12mo`,
  `win_fr_<r>_trend{k}` and `win_fr_<r>_vol{k}`, k = 2…12 (22 per ratio).
- Ê and m̂ features include every `win_*` column (built from announced EPS and fundamentals only: forecast-blind).
- `scripts/build_theories.py` adds both before fitting Ê; `jobs/theories.sbatch` and `jobs/mhat.sbatch` get memory
  for ~3,500 more float32 columns (measure, then right-size).

Not added (a recorded gap): Table A1's quarterly- and annual-clock fundamentals (the same ratios at the previous
statement dates and fiscal-year report rows, ~4,500 more columns).

## Stage 1b: coverage variables (Table A1, "Coverage", 5 lagless columns)

Table A1 lists "history length of the current coverage run, the gap in coverage before it, number of earlier coverage
runs, coverage breaks in the past year" as 5 columns. A coverage run is a maximal sequence of a ticker's base rows
whose fiscal quarters are consecutive (each `pends` one quarter after the previous row's). Columns, built in
`panel.build_panel` (counts: not winsorized; float32), for row t:
- `cov_run_length`: rows in the current run up to and including t.
- `cov_gap_before`: quarters missing between the current run and the previous one (0 for a ticker's first run).
- `cov_prior_runs`: number of earlier runs of the ticker.
- `cov_breaks_past_year`: run starts (breaks) among the ticker's rows whose `pends` fall in the four fiscal quarters
  ending at t's, not counting the ticker's first row.
- `cov_history_length`: the ticker's rows up to and including t (our reading of the fifth column: the paper names
  four phrases for five columns).
m̂ uses them (`mhat_feature_columns`); Ê does not (they describe analyst coverage, not fundamentals).

## Observability: progress lines and `scripts/sherlock peek`

Requested by the user (2026-12-05): a way to look inside running jobs. Long steps were silent (an m̂ fit logged two
lines in an hour; the search printed nothing until a round ended; labeling only at the end).

- **Search progress:** `GAConfig.progress_every` (default 25; 0 = off) and `run_search(..., progress=None)`: every
  `progress_every` generations (counting from 1) the callback gets `{"generation", "best_r2", "best_expr",
  "best_p_bind", "n_evaluated"}`; `run_search_restarts(..., progress=None)` passes it on with `"seed"` added.
  `run_induction(..., progress=None)` passes it to the search with `"round"` added; `scripts/run_induction.py` prints
  one timestamped line per report.
- **Labeling progress:** `labels.progress_line(done, total, calls, spent_usd, sources, errors) -> str` (e.g.
  `"50/920 fills, 230 calls, $1.85, examples: sampled 49, bound_back 28, single_slot 1, errors 0"`);
  `scripts/label_fills.py` prints it every `--progress-every` fills (default 25).
- **`scripts/peek.py RUN_DIR`** (stdlib only, runs on Sherlock's host Python 3.6): a one-screen digest: the job and
  its arguments (`meta.json`); the last 8 log lines (module-system noise dropped); for induction output, one line per
  `round_<r>.json` (selected theory's description, expression and marginal R², or "nothing selected"), and for a
  `search_<r>.json` without its round file, the search's best expression and R̂² ("projection pending"), with the
  rounds' summed LLM spend; for `known.json`, `mhat_report.json`, `gate_report.json` and `scores.json`, their
  headline numbers; for a labels JSONL named by the job's `--out` argument, counts by source and label.
- **`scripts/sherlock peek [RUN]`** runs it on Sherlock for a run (default: the newest), one remote call.

## Attaching an existing m̂ to a rebuilt panel

`scripts/attach_mhat.py --panel P --mhat-from Q --out F`: the search target m̂ only needs refitting when its inputs
change materially; a rebuilt panel with better Ê (stage 2b) but the same rows can reuse an earlier m̂. Reads the keys
(`ticker`, `pends`, `stmt`) and `mhat` from Q, and all of P; requires that P and Q hold the same rows with the same
keys (any order; matched on the keys; duplicate keys are an error), writes P with Q's `mhat` (replacing any `mhat` in
P) to F, and prints how many rows have a finite m̂. Exits non-zero, writing nothing, if any key of P is missing in Q
or the row counts differ.
