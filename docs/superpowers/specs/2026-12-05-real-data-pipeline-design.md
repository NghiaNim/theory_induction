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

Raw variables are winsorized at 1%/99% within calendar month, across tickers, before any lag or difference:
consensus `meanest`, `stdev`, high−low, mean−median per (`statpers` month, fpi); actuals per announcement month
(quarterly and annual separately); returns and |price| per CRSP month. Counts are not winsorized. Revisions, errors
and ΔF are built from the winsorized levels and not winsorized again. Quantiles are pandas' default (linear).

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
winsorized 1/99 within `public_date` month, then read at lags N ∈ {1, 2, 3, 6, 12} months before S_t's month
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
