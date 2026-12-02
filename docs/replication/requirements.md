# Replication requirements — Ma, Mullainathan & Rambachan (Nov 2026), "Machine Learning as a Tool for Theory Induction"

Source: `f251988.pdf` (79 pp., "all results are preliminary"). Page/figure/table references below are to that PDF.

**Provenance.** Sections 1, 2, 4.5 and 5 come from reading the paper directly. Section 4 (data sources, WRDS, IBES
conventions, Afrouzi et al.) was gathered by research agents from the cloned code and from web documentation; each
subsection says how much of it was re-checked. Anything marked *inference* or *estimate* is not a verified fact.

**Goal:** replicate the *full* induction pipeline to produce our own version of **Figure 11**
(out-of-sample R² of the 5 known theories + 10 induced theories on quarterly forecast revisions), then extend it.
The known-theory benchmarks (Figure 1) are considered the easy part.

---

## 1. The pipeline we must build

| # | Stage | What the paper specifies | Where |
|---|-------|--------------------------|-------|
| 0 | **Quarterly IBES panel** | 486,943 firm-quarters, 14,917 firms, 1984–2024; target ΔF_{i,t} = F_t[Y_{t+1}] − F_{t−1}[Y_{t+1}] (N = 405,787); "made at t" = consensus at the **2nd monthly snapshot after the announcement of quarter t** (1st if only one exists); raw vars winsorized 1/99 within month; split-adjusted $/share, not price-deflated | §2.1 fn 3, Table A2 |
| 0b | **9,606 raw features** | lags of EPS, consensus levels/revisions/errors at monthly/quarterly/annual clocks, disagreement stats, 99 ZZL (2025) fundamentals × {12 months, 12 quarters, 8 years}, 5 coverage vars; strict timing rules (forecast info ≤ t−1, fundamentals ≤ month before F_t, announced EPS ≤ F_t) | Table A1 + notes |
| 0c | **Sample split** | by firm: 30% holdout (never touched), rest → 5 folds stratified by coverage & size (~2,091 firms each); search uses folds 1–4; all induced-theory results scored on fold 5 (N ≈ 57,000) | §2.2, A.2, Fig A1 |
| 1a | **Ê_{t−k}[Y_{t+h}]** ("yhat") | forecast-blind ML forecast of future EPS from all fundamentals known at t−k; out-of-fold; horizons h1–h3; lags 0–12 (45 cols). **Model not specified.** | §2.2, A.5 fn 40, Table A4 |
| 1b | **5 known theories** as revision terms | FIRE β(Ê_t−Ê_{t−1}); adaptive β(Y_t−F_{t−1}[Y_t]); sticky β(Ê_t−F_{t−1}[Y_{t+1}]); diagnostic adds θ[(Ê_t−Ê_{t−1})−(Ê_{t−1}−Ê_{t−2})]; constant-gain: within-firm geometric-weighted LS of Y_{s+1} on Y_s, γ fit for R² (→ γ = 1), revision winsorized 1/99 | Table A3, A.5 |
| 1c | **m̂ black box** | stacked ensemble of GBTs + NNs + sequence models (24 models, NNLS stack), multitask pretraining on "hundreds" of auxiliary targets; rotating 5-fold CV; **OOS R² = 0.402** | A.4 |
| 2 | **Search space** | 521 admitted variables (non-missing on ≥ 50% of eval sample, rest zero-filled), 74 ordered families, ops + aggregators with exact semantics, **72 spines** | §4.4, Tables A4–A7 |
| 3a | **LLM proposer / binder** | prompts verbatim (Fig A4, A5) + quarterly/annual domain contexts verbatim (Fig A8, A9); f is bindable if a binder-returned class has the same shape and variable set (constants and variable order free) | §4.5, C.3, App. D |
| 3b | **RF bindability proxy p̂_bind** | calibrated RF (sigmoid, seed 0) on 131 fill features (+14 spine features); trained on LLM labels incl. "bound-back" f′ labels; 5,253 train / 60 held-out; **held-out AUC 0.959, acc 86.7%**; p̂_bind = 0 for shapes outside the spine list; ≤ 2 unary ops per candidate | C.3, Tables A9–A10 |
| 3c | **GA symbolic regression** | mutation (swap variable / move fill to other spine), crossover (same spine), immigrants; fixed-size elite; constants: outer by OLS (rotating folds 1–4), inner by numerical search once on folds 1–4; objective R̂²_m̂ s.t. p̂_bind ≥ 0.5; returns Pareto frontier (R̂²_m̂ vs p̂_bind); converges ≈ 200 gens (run 500). **Population size, rates, generations per round not specified.** | §4.4, C.2, Fig A10 |
| 3d | **LLM projection + selection** | proposer → binder on each frontier function, refit constants, researcher picks best (may reject unbindable / prefer simpler) | C.4, Table A11 |
| 4 | **Portability loop** | naive prompt (Fig A6) vs. loop prompt (Fig A7); 10 contexts (App. E); 3 rounds × 5 proposals; portability = # contexts where summary applies and every x* binds (0 if it does not reproduce the fitted rule). **Grader prompt not given.** | §4.6, Fig 8–9, App. E |
| 5 | **Multiple theories** | each new round maximizes **marginal** R² over theories already found (proposer receives "fitted_residual_coefficient … with controls partialled out"); 7 rounds produced 10 theories, last round = reruns of earlier rounds under new seeds | §4.7 fn 26, Table A14 |
| 6 | **Evaluation** | Fig 11 (alone R², fold 5, 200-draw firm bootstrap), Fig 12 (marginal over known), Fig 13 (pairwise corr), Fig 14 (greedy cumulative), Fig 16–17 (mechanism checks), §5.4 annual port (Fig 18–19, Tables A18–A20, bindings by hand), §5.5 (Fig 20 no-binding SR; Fig 22 porting without words) | §5, App. F–G |

## 2. What the paper hands us vs. what we must reconstruct

**Given verbatim (big head start):** all four LLM prompts, both domain contexts, the 10 context descriptions,
the 72 spine templates, operator/aggregator definitions, the variable and family lists, the RF feature groups,
the 10 final expressions (Table A14) **with fitted constants on fold 5 (Table A16)**, the annual bindings (Table A19),
and the known-theory estimating equations.

**Not specified — we must choose (each is a replication degree of freedom):**
1. Which LLM (vendor/model/temperature) — prompts are dated "July searches".
2. The portability **grader** prompt (only the proposer side is shown).
3. The Ê model (architecture, features, training scheme).
4. m̂ details beyond "24 models, 3 architectures, NNLS, multitask" (auxiliary targets, sequence model inputs).
5. GA hyperparameters; how the inner-constant optimizer works; RF label sampling sizes per spine.
6. Exactly how the round-r residual target is formed (we read it as Frisch–Waugh residualization of m̂ on earlier theories).
7. Fold assignment (random, stratified — cannot be matched; expect sampling noise of roughly the paper's CI widths).
8. Feature-construction code (built on the ZZL 2025 package — see §4).
9. Researcher accept/reject decisions at each round.

**Internal consistency checks we can use:** 0.7 × 405,787 ≈ 283,800 rows in folds 1–5 (Fig 1 note) and ≈ 57,000 in fold 5;
the lagged consensus alone explains R² = 0.924 of F_t[Y_{t+1}] (§2.1).

## 3. Resources and current blockers

| Need | Status (2026-12-01) | Why it matters |
|------|--------------------|----------------|
| WRDS access (IBES summary + actuals, CRSP monthly, WRDS Financial Ratios, IBES–CRSP link) | Not set up yet | Blocks every real-data stage |
| Compute | This Mac: **8 GB RAM**, 6 cores, no CUDA. Full feature matrix ≈ 487k × 9,606 × 4 B ≈ **19 GB** | m̂ and Ê need a ≥ 64 GB machine (GPU optional for the NN/sequence parts). The search stage only needs the 521 admitted columns (~0.6 GB) and fits on the laptop |
| LLM API | No `ANTHROPIC_API_KEY` set; budget not yet set | Blocks proposer/binder labels, projection, portability loop |
| Symbolic-regression engine | Paper's GA is custom (genome = spine + slot fills, cross-spine mutation, same-spine crossover, RF gate). PySR (2.7.3 per a research agent; not checked) fits only the size-capped baseline of Fig 20 | Core of Stage 3 — we write the GA in numpy |
| Which LLM the authors used | Not stated anywhere public (only trace: "work in progress" on Rambachan's site) | Our results will differ by LLM; treat the model as a documented replication choice |

**LLM cost estimate — an estimate, not a measurement.** The call counts below are my assumptions (the paper reports
5,313 labeled examples but not how many LLM calls produced them). Prices: Claude API list prices as of 2026-10: Opus 5.5 $4 in / $20 out per MTok, cache reads $0.20;
Sonnet 5.5 $2 / $10; Haiku 5.5 $0.10 / $0.50; Batch API −50%). Call count for one full run:
RF labels ≈ 2,000 fills × ~4 calls ≈ 8,000; projections ≈ 1,000; portability loop ≈ 150 proposals + 1,500 grading calls;
≈ 11k calls. With a ~6.5k-token cached prefix and ~1–2k output tokens (incl. thinking): **≈ $250–500 per full run on Opus 5.5**
(≈ half with Batch), ≈ $125–250 on Sonnet 5.5. Budget ~3× for development: **≈ $1–1.5k on Opus 5.5**.

## 4. Data sources

### 4.1 The ZZL (2025) package — what it does and doesn't give us

*Source: a research agent's reading of the cloned code. The login and manual-download lines in `code/00_DataDownload.ipynb`
were re-checked directly; the rest is the agent's reading, not re-verified.*

- Public: GitHub `yandi-zhu/Man-versus-Machine-Learning-Revisited` (MIT) and Harvard Dataverse doi:10.7910/DVN/YWZJOP.
  Cloned (read-only, never executed) to `external/zzl2025/`. Python 3.11 Jupyter notebooks `code/00`–`06`, relative paths.
  van Binsbergen–Han–Lopez-Lira code (R/Stata on fake data, no WRDS pulls) is in `external/vbhl2023/`.
- **It is not "just add a WRDS password".** Only CRSP monthly (`crsp.msf` + `msenames` + `msedelist`), Compustat `comp.funda`,
  and the CCM link are pulled in code (`wrds.Connection(wrds_username=…)` + `~/.pgpass`). Six inputs are manual web-query
  downloads that we must replace with SQL:
  `ibes.statsumu_epsus` (unadjusted summary, FPI 0–9), `ibes.actu_epsus` (detail actuals), `ibes.actpsumu_epsus`
  (FY0A/INT0A), `wrdsapps_link_crsp_ibes.ibcrsphist`, `wrdsapps_finratio.firm_ratio`, and an undocumented `comp.fundq`
  (gvkey, datadate, rdq). Plus ~8 small fixes (upper-case column names, FPI as string, missing folders, an Intel-only
  sklearn patch, a delisting-return bug, an OLS model commented out in 05).
- **Its panel ends 2019-12; the theory-induction paper runs to 2024.** We re-pull through 2024.
- **It drops the fields our features need:** `stdev`, `highest`/`lowest`, `medest`, `numest`, `numup`, `numdown` are in
  `statsumu_epsus` but discarded. We keep them.
- Conventions we inherit: rows keyed on month-end of IBES `statpers`; consensus = unadjusted `meanest`, linked by the
  IBES–CRSP table + CUSIP match; actuals = detail actuals ∪ summary actuals (announcement date from `fundq.rdq`);
  **split adjustment** `EPS × cfacshr(statpers month) / cfacshr(announcement month)` (puts actuals on the forecast's
  share basis); share codes 10/11, exchanges 1–3; fundamentals row-lagged one month; FF49-industry × month median fill;
  1/99 winsorization within month (also applied to targets).
- **Firm variables:** 67 WRDS ratios + 26 per-share values reverse-engineered from the ratios (+ ret, prc; ZZL also adds
  4 real-time macro series). The theory-induction paper says it uses **no macro data** (fn 2), so how its "99" decomposes
  is open (67 + 26 + ret + prc = 95; 4 unaccounted).
- **ZZL's statistical forecast is not forecast-blind:** its RF (2,000 trees, depth 7, `max_samples` 0.05, rolling 12-month
  window) uses the analyst consensus as a feature. Our Ê must drop consensus inputs ("forecast-blind" per Fig A8).

### 4.2 WRDS access in practice

*Source: WRDS documentation as reported by a research agent; not independently verified. Confirm before planning around it.*

- `wrds` 3.5.0 (pins `pandas<2.3`, so keep the pull in its own environment). Postgres at `wrds-pgdata.wharton.upenn.edu:9737`;
  auth from `~/.pgpass` or prompt.
- **MFA:** Python/R Postgres connections accept **Duo push only**, sent to the *account holder's* phone; trust lasts up to
  30 days per username + IP; 10 unanswered pushes lock the account. Every new machine/IP needs the account holder
  to approve a push. Plan one bulk pull of raw tables while they are reachable, then work from local parquet.
- **WRDS Cloud compute:** batch jobs up to 8 cores / 48 GB each (150 GB concurrent), 168 h wall clock, no GPUs; compute nodes
  have no internet (so no LLM calls there). Feasible for building the panel and a memory-lean m̂; not for the LLM loop.

### 4.3 IBES conventions to get right

*Source: WRDS/IBES documentation as reported by a research agent; the FPI point is the agent's inference. Verify on the data.*

- Summary files: `statsum_epsus` (split-adjusted to latest, rounded to 2 dp) vs `statsumu_epsus` (unadjusted, own-date basis).
  Follow ZZL/WRDS "Method 3": unadjusted consensus + actuals rescaled by `cfacshr` (daily CRSP is safer than monthly).
- FPI 6–9 = Q1–Q4, 1–5 = FY1–FY5, 0 = LTG. **FPI is relative to `statpers`**, so revisions must match snapshots on
  `fpedats`, not on FPI.
- `statpers` = Thursday before the third Friday each month. The paper's F_t is the **2nd** snapshot after the quarter-t
  announcement (stale pre-announcement estimates survive in the 1st).
- IBES `anndats` and Compustat `rdq` disagree ~20% of the time; ZZL take announcement dates from `rdq` for summary actuals.

### 4.4 Known-theory specifications (Afrouzi et al. 2023)

*Source: a research agent's reading of the AKLMT paper and replication code; not re-verified.*

AKLMT estimate the six models on experimental AR(1) data (true DGP known), not IBES; the theory-induction paper adapts
them with Ê in place of the true expectation (Table A3). AKLMT's constant gain uses weights (1/κ)^(t−s) with κ ≈ 1.06;
the paper fits the gain for R² on IBES and gets γ = 1 (equal weights), winsorizing the CG revision 1/99.
AKLMT code: Dataverse doi:10.7910/DVN/3Q6BHC (Stata/R/MATLAB, no IBES data included).

### 4.5 How the 9,606 columns are counted (decoded from Table A1)

Each "rich" variable with lag depth L contributes **L lags + a trend and a volatility over every window k = 2…L**,
i.e. L + 2(L−1) columns: 99 fundamentals × 34 (L = 12 months) = 3,366; × 34 (12 quarters) = 3,366; × 22 (8 years) = 2,178;
quarterly EPS 13 + 24 = 37; annual EPS 9 + 16 = 25; EPS on the annual clock 8 + 14 = 22. Consensus and disagreement
blocks are plain lags (e.g. 5 horizons × 13 months = 65). The blocks sum exactly to 9,606, which pins down the construction.

## 5. Replication targets (paper numbers to compare against)

All quarterly R² are out-of-sample on ΔF unless noted. "Fold 5" numbers use N ≈ 57,000.

| ID | Quantity | Paper value | Where |
|----|----------|-------------|-------|
| D1 | firm-quarters / firms / median quarters per firm | 486,943 / 14,917 / 19 | Table A2 |
| D2 | ΔF: N, mean, SD, P10, P50, P90 | 405,787, −0.03, 0.16, −0.13, −0.01, 0.05 | Table A2 |
| D3 | F_t[Y_{t+1}]: mean, SD; analysts per consensus mean | 0.33, 0.60; 6.1 | Table A2 |
| D4 | R² of F_t[Y_{t+1}] on F_{t−1}[Y_{t+1}] | 0.924 | §2.1 |
| D5 | annual panel firm-years / firms; annual ΔF N, mean, SD | 110,963 / 13,281; 75,524, −0.22, 0.93 | Table A18 |
| K1 | sticky alone (pooled folds 1–5) | 0.183 | Fig 1 |
| K2 | all five known combined | 0.217 (0.218 on fold 5) | Fig 1, Table A17 |
| K3 | m̂ OOS R² | 0.402 | §2.2 |
| K4 | five known combined, target m̂ | 0.579 | Fig A2 |
| K5 | known theories in publication order: adaptive+rational / +sticky / +CG+diagnostic | 0.135 / 0.212 / +0.006 | Fig 14 |
| S1 | sticky vs. m̂ in the search | R̂²_m̂ 0.472 | Fig A10 |
| S2 | RF proxy held-out AUC / accuracy | 0.959 / 86.7% | Table A10 |
| S3 | no-binding SR vs. m̂ (best induced theory 0.529) | 0.640 | §5.5, Fig 20 |
| T1 | sticky unless bad news, alone (fold 5) | 0.198; +1.6 pp over sticky, CI [1.0, 2.2] | Fig 11 |
| T2 | the other nine, alone | HD sticky 0.191, HD rational 0.118, rolling-target mom. 0.074, price trend 0.053, worst return 0.053, saturating EC 0.030 (Table A14; 3.5% in Table 2), fixed-target mom. 0.024, stale level 0.016, rational-update vol. 0.012 | Table A14, Table 2 |
| T3 | fitted constants of sticky unless bad news (fold 5) | β 0.314, γ 0.245, δ 0.54, κ 0.05 | Fig 15, Table A16 |
| T4 | HD sticky γ (Fig 16 curve) | 0.239 | Fig 16, A12 |
| T5 | best two induced together; all ten together | 0.234; 0.275 (closes 32.5% of gap) | Fig 14 |
| T6 | marginal R² CI above zero | 8 of 10 induced vs 2 of 5 known | Fig 12 |
| T7 | mean pairwise corr of fitted predictions | induced 0.17 vs known 0.47 | Fig 13 |
| P1 | naive vs. loop: share of descriptions with analyst-specific terms (quarter/analyst/consensus/earnings/month/stock) | 0.90/0.66/0.50/0.24/0.20/0.20 → all 0 | Fig 8 |
| A1 | annual: sticky unless bad news vs sticky | 0.637 vs 0.628 (+0.9 pp, CI [0.4, 1.4]) | Fig 18 |
| A2 | annual: five known; all ten alone close X% of gap | 0.643; 18.9% (CI [5.4, 31.8]) | Fig 19, Table A17 |
| A3 | annual porting without words | ≈ 0 for all ten | Fig 22 |

**What "replicated" should mean for the induced theories:** our GA and LLM will not produce identical theories.
Success = (i) frozen-theory check passes (the paper's 10 published expressions, refit on our fold 5, land near T1–T2),
and (ii) our own induced set reproduces the qualitative claims: best induced theory beats sticky by a CI-separated margin,
most induced theories add marginal R² over the five known, and the set closes a substantial share (paper: ~⅓) of the gap to m̂.
