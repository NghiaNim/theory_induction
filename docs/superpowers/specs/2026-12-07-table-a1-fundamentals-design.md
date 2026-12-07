# Table A1 fundamentals rebuild (staged): design

Requested by the user (2026-12-06, "ok yes" to rebuilding the fundamentals to Table A1 with ZZL (2025) as the
reference; 2026-12-07, "let's do staged!"). Extends stages 2 and 2b of
`docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md`.

## Why

Our known theories and m̂ sit below the paper. On the latest theories run (job of run
20261206-201119-theories-9JS6LQ, `known.json`; log 2026-12-06):

| | pooled CV | fold 5 | paper |
|---|---|---|---|
| sticky (K1) | 0.150 | 0.162 | 0.183 pooled |
| all five (K2) | 0.169 | 0.181 | 0.217 |
| FIRE | 0.051 | 0.063 | about 0.108 |
| m̂ (K3, run 20261206-201131-mhat-AFCEKI) | | 0.352 | 0.402 |

Ê R² on the targets is 0.774 / 0.749 / 0.733 (h1/h2/h3). The known theories are built on Ê (`yhat_q_*`,
`theory_*`), so their gap goes through Ê quality. That attribution is an inference, not verified; stage 1's read
tests it.

Table A1 has 99 fundamentals on three clocks: monthly (12 months), quarterly (12 quarters) and annual (8 years). That
comes to 3,366 + 3,366 + 2,178 = 8,910 columns. We have 82 firm-ratio columns on the monthly clock only
(82 × 34 = 2,788 columns). Missing: the 26 per-share values (Ê predicts EPS in $/share, and apart from EPS lags and
prices it has no per-share scale feature), trend and volatility windows over returns and prices, and the two slower
clocks.

## Goals, non-goals, anti-goals

- **Stage 1 goal:** the monthly clock carries our reading of Table A1's fundamentals: 67 ratios, 26 per-share values,
  CRSP ret and prc, each with 12 lags plus trend and volatility over windows k = 2..12. Then a theories-only rerun
  reads how much Ê, K1, K2 and FIRE moved.
- **Stage 2 goal:** the quarterly and annual clocks, then the full chain m̂ → induction → Figure 11.
- **Non-goals:**
  - ZZL's industry-median fill of missing values. Table A4 zero-fills missing theory inputs, and HGB takes NaN
    natively.
  - Macro data: paper footnote 2 says it uses none.
  - Any constructed feature beyond lags and lag windows (Table A1 notes).
- **Anti-goals:**
  - Look-ahead: no fundamental dated in or after the statement month M of F_t.
  - Clipping a basis-carrying value before converting it to the row's basis. This is how the FIRE outliers escaped
    (decisions.md, 2026-12-06).

## Approaches (the user picked staged)

1. **Staged (chosen):**
   - Stage 1 is the monthly clock only, about 600 new columns, followed by a cheap read (theories run, about 1 h, no
     LLM spend).
   - Stage 2 adds the two clocks once we know what stage 1 bought.
   - Trade-off: two rebuild cycles, but each step's effect on Ê is measured separately.
2. **Full Table A1 in one go:** one cycle, but about 6,100 new columns at once. There is no way to tell which part
   moved Ê, and a bug costs a full 9,700-column rebuild.
3. **Clocks only:** keeps today's 82 ratios and skips the per-share values, which are the likely main lever (an
   inference).

## The 99 fundamentals (the paper is inconsistent; decided: reading A, 95)

Table A1 describes them as "the 99 accounting ratios and market variables" of ZZL (2025): the WRDS financial-ratio
suite, CRSP market variables, and per-share fundamentals recovered from the ratios. Paper fn 2 sits on the sentence
introducing the 9,606 columns. It says the paper uses no macroeconomic data, so macro series are not Ê or m̂ inputs.

ZZL's code (read only) defines:

- **Feature sets:**
  - `01_Preprocess.ipynb` cell 26 lists `ratio_chars` (67), `per_share_chars` (26) and `macro_chars` (4).
  - Cell 27 lags exactly `ratio_chars + per_share_chars + macro_chars + fundamental_chars`.
  - `04_RF_variants.ipynb` cell 10 (the per-share model): `x_cols = ratio_chars + per_share_chars +
    [ret, prc, EPS lag, analyst forecast] + [RGDP, RCON, INDPROD, UNEMP]`.
  - Leaving out the EPS lag and the forecast (Table A1 counts those in their own rows), that is 67 + 26 + 2 + 4 =
    **99**.
- **Formulas:** cell 19 has the 26 per-share formulas.
- **CRSP columns merged but never used as features:** `shrout`, `ME` (= prc × shrout), `prc_l1` (the previous
  month's price), `bh1m` (the next month's return, used only in ZZL's portfolio sorts) and `siccd`.

So the paper's 99 most likely copies ZZL's count, which includes macro, while fn 2 drops macro. The column total
can't tell the readings apart: it is 9,606 under any reading in which the 99 holds. The readings are:

| Reading | Fundamentals | Monthly columns | Grounded in |
|---|---|---|---|
| **A (decided by the user, 2026-12-07)** 67 + 26 + ret + prc | 95 | 3,230 | ZZL's feature lists and fn 2; 4 variables short of Table A1's count |
| B: A + shrout, ME, prc_l1 | 98 | 3,332 | the count only; columns ZZL never used as features |
| C: B + bh1m | 99 | 3,366 | the count only; bh1m read at N = 1 is the return over the statement month M itself, which ends after F_t (look-ahead under Table A1's own timing note) |

The macro reading (99 with RGDP, RCON, INDPROD, UNEMP) contradicts fn 2 and is not offered.

Why not B or C:
- On our monthly clock (the value of month M − N, N = 1..12), `prc_l1` at N is prc at N + 1 and `bh1m` at N is ret
  at N − 1, so 11 of 12 lags of each duplicate columns we have.
- Only `shrout` and `ME` would be new, and `mcap` (month M − 1) already carries size.
- The cost if the paper did use one of them: 3 or 4 variables (102 or 136 monthly columns) that we lack, most of it
  redundant.

`ret` and `prc` are already in the panel as `ret_t_b1..12mo` and `prc_t_b1..12mo` (vocabulary columns, Fig A8). They
are in the row's basis and clipped within the statement month. They are reused as they are; only their windows are
new.

Dropped from today's firm-ratio set (15 columns):
- `be`, `pe_op_basic`, `pe_op_dil`: not in ZZL's 67;
- `ret_crsp`, `price`, `mktcap`: the ratio suite's own copies of CRSP values the panel already has (`ret_t`, `prc_t`,
  `mcap`);
- `gsector` and `ffi5`..`ffi49`: industry codes, not ratios.

## Stage 1: the monthly clock

**Ratios (67).** `fundamentals.FR_RATIOS` is ZZL's `ratio_chars`, lowercased; every name is in our
`wrdsapps_finratio.firm_ratio` pull (checked on the 2020 file). `build_fundamentals` emits only these. The
convention is unchanged:
- winsorized 1/99 within `public_date` month over all firm-ratio records;
- read at month M − N as `fr_<ratio>_b<N>mo`;
- no share basis.

**Per-share values (26).**
- **Inputs:** ZZL's cell-19 formulas, evaluated per (PERMNO, month d) on that month's raw (unwinsorized) ratios and
  CRSP |prc| of the same month d, the pairing ZZL's merge on `YearMonth` makes. ±inf becomes NaN.
- **Formulas, verbatim (my call):** this includes the two that look inverted, `EBIT_p = debt_ebitda / tot_debt_p`
  and `invcap_p = debt_invcap / LT_debt_p`, and their dependents (`evm_p`, `c_equity_p`). The paper builds on ZZL's
  package. If the paper fixed them, 4 variables (136 columns) differ.
- **Basis (my call):** each formula is evaluated on month d's ratios and on month d's price converted to row t's
  basis, |prc(d)| × cfacpr(M) / cfacpr(d). That makes every one split-invariant whichever way it scales with price:
  - 22 of the 26 scale with price;
  - 4 scale with 1/price under the verbatim formulas: `EBIT_p` and `invcap_p` divide by a price-scaled value, and
    `evm_p` and `c_equity_p` inherit that.

  One uniform price-direction factor would move those four by the square of the split factor.
- **Clip:** after the conversion, 1/99 within the statement month over in-panel rows. This is the panel convention
  (`panel._winsorize_by_month`, the same rule as `yhat_columns`).
- **Names:** `fr_<zzl name lowercased>_b<N>mo`, e.g. `fr_dividend_p_b3mo`, `fr_cur_debt_p_b1mo`. There are no name
  collisions with the 67.

**Prices and factors for the per-share values.**
- **Source:** `crsp.msf` under `--raw`, already pulled, with the columns the panel uses (`panel.RAW_COLUMNS`). Use
  CRSP's unclipped |prc| and cfacpr, not the panel's clipped `prc_t` columns.
- **Zero price:** a zero price is missing, CRSP's no-price code.
- **Factor rule:** the same as `panel._Crsp`. A month without a usable factor takes the PERMNO's nearest known one; a
  PERMNO without any gets 1; a row with no PERMNO link gets NaN. Reuse it rather than re-implement it.

**Windows.** `windows.fundamental_windows` already builds windows for every `fr_<v>_b1..12mo` ladder, so every new
`fr_` variable gets its 22 window columns. New: the same windows over the panel's `ret_t` and `prc_t` ladders,
named `win_ret_t_{trend,vol}<k>` and `win_prc_t_{trend,vol}<k>`, k = 2..12 (44 columns).

**Count.** Monthly fundamentals = (67 + 26 + ret + prc) × 34 = 95 × 34 = 3,230. The 24 `ret_t`/`prc_t` lags already
exist.

**Pipeline.**
- `scripts/build_theories.py` reads `crsp.msf` from `--raw` alongside the firm ratios.
- Ê (`ehat_feature_columns`) and m̂ (`mhat_feature_columns`) take every `fr_*`/`win_*` column, plus the vocabulary
  `ret_t`/`prc_t`, so they pick the new columns up by prefix.
- Memory: net about +420 float32 columns over today's 3,633. That is +884 per-share and +44 ret/prc windows, minus
  510 for the 15 dropped ratios. `jobs/theories.sbatch` memory is re-measured, then
  right-sized.

**Stage 1 read.**
- **Run:** a theories-only rerun on the current panel (run 20261206-183943-panel-XM8k3k).
- **Report against the previous theories run:**
  - `ehat_r2_h1..3`;
  - sticky and all five, pooled and fold 5, against K1/K2;
  - FIRE fold 5.
- **What it doesn't run:** no m̂, induction or Figure 11 on stage 1 alone (my call: that saves about 8 h of compute
  and the LLM spend for a result stage 2 replaces).
- **Stage 2 goes ahead whatever the read shows**, since it is part of Table A1. The read only says what each stage
  bought.

## Stage 2 (sketch; detailed design after stage 1's read)

- **Quarterly clock:** for n = 1..12, the monthly-clock reading as of row t − n, where row t − n is the firm's n-th
  previous statement row (its month M(t − n) − 1 value). Converted to row t's basis and clipped within row t's
  statement month. Named `fr_<v>_b<n>qtr`, with windows k = 2..12: 95 × 34 = 3,230 columns (Table A1: 3,366 at 99).
- **Annual clock:** for k = 1..8, the reading as of the k-th previous fiscal-year-report row (the panel's `slot(k)`
  walk), named `fr_<v>_b<k>yr`. Windows k = 2..8 give 95 × 22 = 2,090 columns (Table A1: 2,178).
- **Size (estimate):** about 9,700 float32 columns × 306k rows ≈ 12 GB for the panel alone. The theories and m̂ jobs
  likely need 64–96 GB, and m̂ wall time roughly 3× today's 1.5 h. Measure on stage 1 and extrapolate before
  submitting.
- **Then the full chain:** m̂ → induction ($10 cap per run, within the approved budget) → Figure 11.

## Evals for stage 1 (main agent writes them first; they must fail before any code)

1. **Ratio set:** `build_fundamentals` emits `fr_<r>_b<N>mo` for exactly the 67 `FR_RATIOS`, and none of the 15
   dropped columns.
2. **Per-share formulas:** on a planted record (known ratios and prc), a hand-computed set matches ZZL's formulas at
   N = 1. The set covers `dividend_p`, `be_p`, `liability_p`, `total_asset_p`, `ebit_p`, `evm_p`, `invcap_p`,
   `c_equity_p` and `ptpm_p`.
3. **Clock:** a value dated month M − N appears in `_b<N>mo`, and nothing dated month M (the statement month)
   appears in any column.
4. **Basis:** take a planted 2:1 forward split between d and M:
   - the 22 price-scaled per-share values scale by cfacpr(M) / cfacpr(d);
   - `ebit_p`, `evm_p`, `invcap_p` and `c_equity_p` scale by its inverse;
   - the ratios are unchanged;
   - an unlinked row is NaN.
5. **Clip after conversion:** on a 120-ticker fixture like the yhat one, the output equals the converted values
   clipped to the in-panel 1/99 quantiles of the statement month. A reverse-split row's lag is caught, not passed
   through.
6. **Windows:** `win_ret_t_*` and `win_prc_t_*` exist with Table A6 semantics, and every new `fr_` variable has its
   22 windows.
7. **Count:** the completed panel's monthly fundamentals count is 95 × 34 = 3,230: our version of the Table A1 row.
8. **Integration:** `scripts/build_theories.py` on the small synthetic raw fixture reads `crsp.msf` and still writes
   `known.json`.

## Left to the builder

- Module layout: extend `fundamentals.py` or add a sibling.
- How `panel._Crsp` and `panel._winsorize_by_month` are shared: make them public or import them as they are.
- Array layout and memory tactics, within the float32, column-major pattern of `windows.py` and `yhat.py`.
