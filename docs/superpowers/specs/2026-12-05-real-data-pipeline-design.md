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
