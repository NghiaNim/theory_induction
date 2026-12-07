# Decisions and known gaps

Judgment calls made while building workstream 1, each with what it costs if wrong. Add new ones here.

## Rulings

| Area | Decision | Why | Cost if wrong |
|---|---|---|---|
| Aggregates | trend/std/range need ≥ 2 finite members; mean/max/min/decay need 1 | paper: decay at c → 0 is the newest member, which must work on 1-member rows | short histories get a value instead of NaN |
| Synthetic noise | `PlantedSpec.noise_sd`, `mhat_noise_sd` are multiples of sd(signal) | makes the planted R² controllable (1.5 → R² ≈ 0.31) | none |
| Decay rate | clipped to [−1, 1] when fitting (paper allows \|c\| ≤ 50) | keeps decay a recency-weighted average; all published γ are 0.24–0.30 | misses theories that up-weight older history |
| Search fitting | 2 memoized coordinate sweeps + Nelder–Mead ≤ 8·dim in search mode; final mode 200·dim, 3 starts | 3× faster per candidate, same recovery | slightly under-fit constants in search; final fit re-optimizes |
| Local step | `GAConfig.local_search_top=1`: best new elite gets single-slot swaps (≤ `local_search_max`=60 per slot). **Not in the paper.** | laptop budget is ~25–60 generations vs the paper's ~500; plain GA stalled | search dynamics differ from the authors'; set 0 to disable |
| Spine moves | any other spine, carrying as many fills as fit | restricting to spines that host every fill made spines only grow and stalled search | none (original behavior) |
| Units gate | rejects ± across units, exp of non-dimensionless, log of signed EPS | first run exploited `exp(gap)·sgate(log F)` as an \|F\| proxy (cf. Fig 20) | may exclude shapes the LLM binder accepts after normalization |
| Huge values | \|prediction\| ≥ 1e100 treated as missing (zero-filled) | avoids OLS overflow | none for sane theories |
| Rounds 2+ | earlier theories enter as fixed controls; score = marginal CV R² | paper §4.7 marginal R² (the first version residualized only the target and mis-ranked collinear candidates) | none |
| Pareto frontier | restricted to p_bind ≥ 0.5, O(n log n) sweep | matches Fig A11 / App. F.4 | projection misses low-p_bind candidates once the RF gate exists |
| Recovery tests | fast test asserts the reliable behavior (sticky mechanism, ≥ 0.9 × ceiling); exact recovery in slow tests with `run_search_restarts` over 3 seeds | measured: exact recovery at pop 40 × 15 gens in 1/6 seeds | exact recovery only checked in the slow suite |
| Experiment | either round order accepted for the two planted terms | marginal-R² procedure doesn't fix the order | none |
| Commits | none during execution until the user asked | system rule | none |
| SSE in the search | Frisch–Waugh projector: intercept and controls factored out once by QR, candidates residualized per call | measured 8–11× faster per SSE; exactly equal to the joint regression (`test_projector_sse_equals_joint_regression`) | none |
| Shared subtrees | the parser returns equal subtrees as one object, so the memo evaluates repeated slots once | 22 of 72 spines repeat a slot (e.g. `A1 * sgate(A1, …)`) | none (structural equality unchanged) |
| Aggregate windows | the parser rejects non-constant `k=`/`c=` arguments | makes `parse` a complete validator for LLM output | none |
| Planted constants | `PlantedSpec` defaults read Table A16 from `paper_theories`; the experiment's `ret_beta` default is the paper's 0.5215 (was 0.52) | one source for paper numbers | none |

## Known gaps

- **Folds are not stratified.** The paper stratifies firms by coverage and size (Fig A1); `synth.assign_folds` is a
  plain random split. Needed before real-data results are compared with the paper.
- No process-parallel evaluation (`n_jobs > 1` raises): real-data searches need it or a bigger machine.
- Threshold grid uses interpolated quantiles: on 2-valued data, duplicate partitions and an always-on cut.
- `price_trend` should fix k = 4 (Table A14); `saturating_error_correction` omits the free decay constant on
  `WALK__fe_q` (Table A16 note); rational-update volatility member count k vs k+1 (Tables A14 vs A6) undocumented.
- Damped spines: c1 not identified separately from the outer β; report β·c1 and c2/c1 for comparison with Table A16
  and for the LLM proposer.
- Search scores on an 8k–20k row subsample; elites are not re-scored on all search rows before choosing the best
  (closing: `GAConfig.rescore_top`, ruling of 2026-12-05 below).
- `UnitsGate` treats returns as distinct from unitless (Fig A4 calls them unitless).
- `GAConfig.max_unary` is ignored (the module constant 2 is used).
- float32 storage of whole-cent values can flip inclusive thresholds exactly at the cut.
- `eval_r2` has no row mask (the paper scores only rows where m̂ is defined).
- `agg_std`/`agg_range` with one finite member return NaN where the paper's renormalized formula gives 0.
- Synthetic distractor columns are iid per row, and `numup` can exceed `numest`.

## Search-budget experiment (set 2026-12-03, before the runs)

Question: on the planted synthetic panel (full 765-column vocabulary, 2 rounds, 8 seeds = 8 panels), which
search budget makes recovery reliable before real data? Baseline: 200 generations × 1 restart (Sherlock run
`20261203-222000-synthetic-wguHXj`): gap closed 0.91–1.02 (6/8 ≥ 1.0), worst-recent-return found 8/8,
sticky-with-bad-news-switch found as its own round 5/8; seeds 3 and 7 stalled by generation 17.

Arms, same seeds 0–7: 500 × 1, 200 × 3, 500 × 3 (generations × restarts; paper: converges ~200, runs 500,
App. C.2; reruns under new seeds, fn 26).

A budget is adopted for real-data search if, on all 8 seeds: (1) gap closed ≥ 0.95; (2) a round finds the
worst-recent-return term (`agg_min(WALK__ret_t, …)`); (3) in ≥ 7/8 seeds a separate round finds a sticky-family
term switched by a bad-news variable. Expected to remain under any budget (units-only gate, see Known gaps):
merged terms and near-constant extra factors.

Scoring, fixed 2026-12-04 before any arm's results were read (`scripts/summarize_synthetic.py`): *return term* =
a round whose formula contains `agg_min(WALK__ret_t`; *sticky with a bad-news switch* = a round whose formula
contains `WALK__theory_sticky_q` or `theory_sticky_q_b`, a `gate(`/`sgate(` whose first argument is (optionally
inside `dead(`) a last-surprise column (`fe_q_b<k>qtr` or `theory_adaptive_q_b<k>qtr`), and no `agg_min(WALK__ret_t`
(a separate term, not merged). On the baseline this gives seeds 0, 2, 4, 5, 6 (5/8), as read by hand.

Outcomes under that rule (v1): **500 × 1: no** (gap ≥ 0.95 7/8, return 8/8, sticky 4/8; by hand 5/8: seed 5's
`sgate(sign(dead(fe_q_b1qtr)))` is the mechanism, v1 misses the `sign(`). **200 × 3: no** (gap 8/8, return 8/8,
sticky 3/8; by hand 7/8: seeds 0, 3, 4, 7 wrap the surprise in `dead(dead(…))` or `sign(dead(…))`). More generations
rescued seed 3's late gains (last gain at generation 415) but not seed 7's early stall; restarts rescued seed 7
(0.906 → 1.013).

**Rule v2, fixed 2026-12-04 after reading arms A and B, before reading arm C:** as v1, but the gate's first argument
may wrap the surprise column in any chain of `dead(` and `sign(` (not `abs(`, which discards the sign that makes it
bad news). v1 verdicts above stand. Arm C (500 × 3) is scored under v2; because v2 was informed by arm B, 200 × 3 is
re-run on fresh seeds 8–15 and adopted only if that run passes v2.

**Arm C, 500 × 3 (run `20261203-231208-synthetic-N1hHf8`), first read under v2: adopt** (gap ≥ 0.95 8/8, return
8/8, sticky 8/8; v1: no, sticky 4/8). Each seed took 2.1–2.7 h on one core. So 500 generations × 3 restarts is
the adopted search budget for real data; 200 × 3 (about half the cost) replaces it only if the fresh-seed re-run
(seeds 8–15) passes v2. Still expected under any budget: near-constant extra factors (units-only gate).

**200 × 3 on fresh seeds 8–15 (run `20261204-021239-synthetic-6EQlPW`), under v2: no** (gap ≥ 0.95 6/8: seeds 10
at 0.888 and 11 at 0.811; return 8/8; sticky 6/8, need 7/8; v1: sticky 5/8). In both sticky misses (seeds 11, 13)
a round merges the sticky term with `sgate(agg_min(WALK__ret_t, …))` instead of finding it separately. Each seed
took 32–46 min on 2 cores. So **500 × 3 stays the adopted budget.** The same budget read 7/8 on seeds 0–7 and 6/8
on seeds 8–15, so one 8-seed read moves by a seed or two; 500 × 3's 8/8 has that margin, but it is also one read.

## Cluster performance (measured on Sherlock, 2026-12-04)

- **One BLAS thread for the whole run.** numpy's and scipy's OpenBLAS copies start at the allocation's core count
  despite `OMP_NUM_THREADS=1`; `run_search`'s `threadpool_limits(1)` restored that on exit, so the final fold-5
  scoring spun 16 threads (CPU/wall 14.5, same result and wall time as 1.0). Fixed: `run_synthetic_experiment.py`
  holds `threadpool_limits(1)` for the whole run, jobs set `OPENBLAS_NUM_THREADS=1`; `test_blas_threads.py`.
- **Not memory bandwidth:** 1/4/8 independent processes on one Sapphire Rapids node cost 15.9 ms per fit each.
- **Core sweep** (full vocabulary, 2 rounds x 30 generations, one restart, AMD Siena nodes, after the fix): wall
  343 / 213 / 149 / 129 / 120 / 124 / 119 s at 1 / 2 / 4 / 6 / 8 / 12 / 16 cores; total CPU flat at 325-355 s; peak
  memory 1.5 GB + ~0.3 GB per worker. Fits wall = 83 s + 260 s / cores: the 83 s is mostly the final fold-5 scoring
  (12 fits, serial) plus worker start-up per search, so this job tops out near 4x. Efficiency 81 % at 2 cores,
  58 % at 4, 36 % at 8.
- **Search alone** (one round, 30 generations, Sapphire Rapids): 107 / 31.5 / 22.6 / 27.7 s at 1 / 4 / 8 / 16 workers;
  at 16 workers on 16 cores fits wait for a core (fit wall / fit CPU 1.68), so use fewer workers than cores there.
- **Clean phase breakdown** (after the BLAS fix and parallel final scoring; Siena, same job): 1 core 317 s =
  panel 2 + search 260 + final scoring 55; 8 workers 98 s = panel 2 + search 50 (**5.2x**) + final scoring 45.5
  (1.2x: bounded by its slowest single fit, ~40 s, not by the number of fits). The earlier reading that the 83 s
  floor was "the 12 final fits" came from a run with the BLAS bug and was wrong about the mechanism. For long runs
  (500 x 3: ~13,000 s of serial search) the fixed ~50 s of scoring is negligible, so their speedup is the search's:
  ~5x on 8 workers. Parallel final scoring is kept (correct, small gain); splitting the slowest fit's 3 starts is
  possible but not worth it now.
- **Next:** size jobs from this model (`docs/superpowers/specs/2026-12-04-job-sizing-design.md`).
- **Job sizing model** (`jobs/sizing.json`, plan `docs/superpowers/plans/2026-12-04-job-sizing.md`):
  - Search speedup by workers, job 54729909 (one AMD Siena node, full vocabulary, 2 rounds x 30 generations, one
    run per worker count in a 16-core allocation): search wall 259.5 / 135.6 / 75.6 / 49.4 / 44.4 / 45.4 s at
    1 / 2 / 4 / 8 / 12 / 15 workers, so 1.914 / 3.433 / 5.253 / 5.845 / 5.716x. Efficiency at 12 workers is 49 %,
    so long runs stop at 8 cores. Final scoring 54.8 s on one core, 45-46 s with workers.
  - `fixed_s` 83.8 and `seconds_per_generation` 3.0331: weighted least squares (weights 1/T^2) over all 57
    completed full-vocabulary synthetic runs to 2026-12-04, as `calibrate` will do. Seconds per generation fall as
    runs get longer (about 4.1 s at 30 generations, 2.9 s at 500, our reading: more repeated candidates hit the
    cache), so the fit splits the difference: median error 12 %, largest under-estimate 1.38x (a 200 x 3 seed),
    inside the 1.5x + 10 min limit. Without the one 16-core run from before the BLAS fix (2.4x its prediction):
    81.4 and 3.0383.
  - With it: the 30-generation job gets 2 cores (efficiency 75 % at 2, 49 % at 4), 500 x 3 gets 8 (63 %).
  - Arrays follow the finish-time rule alone, as the spec says, so an 8-task 500 x 3 array gets 12 cores per task
    (efficiency 47 %, all 96 cores at once, 27 min) because the default assumes all 160 `tdesilva` cores are free.
    When the partition is busy, pass `--free N` (or `-c`). Implementation choices beyond the plan's rulings: a
    one-task array is sized as one run; `calibrate` leaves an entry (and its date) alone when the refit gives the
    same values from the same number of runs.
  - First auto-sized run (job 54736918, 2 rounds x 30 generations, full vocabulary): planned 2 cores, 15 min,
    3G, estimate 182 s; took 203 s (1.12x) and 2.2 GB on a Siena node. `calibrate` on the real history gave
    the same fit as the hand fit above (3.0332 s per generation after rounding the speedups).
  - Memory 1.5 GB + 0.35 GB per worker covers every run's MaxRSS (1.2-1.5 GB at 1 core, 6.4-6.7 GB at 16); 500 x 3
    used no more than 30 generations, so memory does not grow with run length.
- **Long-run core experiment (set 2026-12-05, before the runs).** Question (the open array-policy question): for
  long runs, how many cores per task? The speedup table above was measured on 30-generation runs; 500 x 3 runs
  are ~100x longer and spend a larger share of time in the parallel search, so their curve may differ.
  Arms: the adopted budget (full vocabulary, 2 rounds, 500 generations x 3 restarts) on fresh seeds 8-15 as
  three arrays at `-c 1`, `-c 8`, `-c 12`, all pinned to one CPU type. Same seeds, so the arms do identical work
  (`tests/test_search_parallel.py`); reports that differ void the timing comparison until explained. Per seed:
  speedup S(c) = T(1)/T(c), efficiency E(c) = S(c)/c; per arm: makespan and core-hours.
  Rules: (1) arrays get no more cores per task than the largest c with measured long-run E >= 0.5 (the
  single-run floor); the finish-time rule then works within that cap. (2) If the long-run speedups at 8 or 12
  differ from `jobs/sizing.json` by more than 10%, the table is refit from these runs. (3) The 1-core arm is also
  the fresh-seed check of 500 x 3, scored under rule v2 (adopted budget stays if it passes; if not, recorded
  as a second read with its misses).
  Submitted 2026-12-05 with `--auto -C CPU_GEN:SIE` (the explicit `-c` wins; time limits raised to 2 h for the 8-
  and 12-core arms and 4.5 h for 1 core so a slower long-run curve cannot time out): `-c 8` run
  `20261205-013545-synthetic-Y92w7B` (job 54799914), `-c 12` run `20261205-014456-synthetic-lLnJRs` (job 54800389),
  `-c 1` run `20261205-014552-synthetic-1hD2uj` (job 54800444). The first attempt at the 1- and 12-core arms failed
  before submitting (an rsync race on agent worktree files, and `scripts/sherlock` replaced while running); the
  push now ignores `.claude/worktrees/`, and stray worktree copies were removed from the project dir and the run
  snapshots (the jobs never read them).
- **Long-run core experiment, first read (2026-12-05, 8- and 12-core arms done; 1-core arm still running).** Same work
  in both arms (total CPU ~3:00 h per seed either way). Wall per seed: 8 cores 1,548–1,906 s (mean 1,688), 12 cores
  1,162–1,333 s (mean 1,234); paired by seed, 12 cores are 1.33–1.43x faster (mean 1.37x) for 1.5x the cores. CPU/wall
  6.4 of 8 (80%) and 8.9 of 12 (74%). The sizing model predicted 1,820 s and 1,644 s: right within 7% at 8 cores, 33%
  too slow at 12 (its short-run table's s(12) = 5.85; the long runs imply ~7.9 with T(1) at the model's 9,202 s).
  Efficiency at 12 is 0.61 with that T(1), 0.73 if T(1) equals the parallel runs' CPU time, so both arms clear the
  0.5 floor either way: on long runs the finish-time choice (12 per task) and the efficiency floor agree. The final
  E(c) and the refit of `jobs/sizing.json` (pre-registered rule 2: s(12) is off by > 10%) wait for the 1-core arm.
  Memory: 4.1–4.45 GB at 8 workers and 5.6–5.9 GB at 12 (70–74% of the 6G/8G requests; the model's 1.5 + 0.35 GB per
  worker is 3–4% under the peaks and the 1.3x factor covers it).
- **Long-run core experiment, final (2026-12-05; all 24 tasks done).** Reports identical across 1, 8 and 12 cores
  (16 seed-arm pairs: same expressions, same round R², fold-5 scores equal to 1e-6), so the timing comparison holds.
  One core: 9,772–11,622 s (mean 10,641). Speedup 6.31x at 8 cores (efficiency 0.79, min 0.76) and 8.62x at 12 (0.72,
  min 0.70); search-part speedups (fixed part removed) 6.59 and 9.18. Rules as set before the runs: (1) arrays of long
  runs get 12 cores per task (the largest measured c with E >= 0.5), and on long runs that is also what the finish-time
  rule picks, so the array-policy question is settled for them; (2) the table's s(8) and s(12) were off by 20% and 47%,
  so `jobs/sizing.json` now holds 6.587 and 9.18 (the short-run 1/2/4 values stay; short runs are minutes and the
  1.5x + 10 min limit covers them), and `calibrate` over 82 completed tasks refit fixed_s 89.6, seconds per generation
  3.1606 (long-run estimates now ~10% under, inside the limit); 16 cores are unmeasured, so `max_cpus` is 12 (a flat
  s(15) = s(12) had made single runs take 16 cores at no gain); (3) fresh-seed check of 500 x 3 under rule v2: adopt
  (gap >= 0.95 8/8, return term 8/8, sticky with a bad-news switch 8/8): the adopted budget passes on both 8-seed reads.
- **Pipeline jobs right-sized (2026-12-05)** from their first runs (memory = 1.5x peak RSS, cores = CPU/wall rounded up,
  at least 2 where memory > 8 GB since `normal` allows 8 GB per core): panel 70 s, 8.0 GB, 0.8 cores used of 5–9
  allocated (64G had made Slurm allocate cores for the memory) → `-c 2 --mem 12G -t 00:20:00`; theories 591 s, 26.2 GB,
  6.2 of 8 cores → `-c 8 --mem 40G -t 00:45:00`; figure11 55 s, 1.6 GB, 2.4 of 5 → `-c 2 --mem 4G -t 00:20:00`; setup
  130 s, 1.2 GB, 1.2 of 4 → `-c 2 --mem 4G`. m̂, labels and induction are sized after their first runs.
- **Ê exploration 2 (job 54838952, 2026-12-05):** on the same out-of-fold protocol, adding Table A1-style window
  features (EPS trend/volatility over every window, fundamentals' changes and spread over their five lags) raised
  Ê(h1) R² from 0.755 to 0.772 and the sticky theory's pooled-CV R² from 0.118 to 0.148 (paper 0.183); a stronger
  booster (255 leaves, 3,000 iterations) added nothing (0.770 / 0.148), and a residual on last quarter's EPS was
  worse (0.727 / 0.137). This validated stage 2b (the fuller Table A1 windows, 12 monthly lags).
- **Real-data induction search, first measurement (job 54839317, run `20261205-133430-induction-PQRjau`, no LLM
  spend):** 305,815 search rows (folds 1–5 with finite m̂), 570 admitted columns in 76 families (paper 521/74); one
  round of 500 × 3 took 571 s on 12 cores with a 10.3 GB peak, but CPU/wall was only 2.7 (22%), so induction rounds
  run on 4 cores with 16G. Round-1 frontier (R̂² against m̂, p̂_bind): a smoothed-Ê-minus-lagged-consensus gap
  (0.343, 0.68) and sticky terms modulated by gates on Ê, sticky or the lagged consensus (0.318–0.339) — the sticky
  family the paper's best theories come from.
- **LLM budget approved by the user (2026-12-05): ~$45** (labels capped at $30 for 1,000 fills, induction at $15);
  spend before it $2.58. Chain submitted: labels `…-labels-svTjhu` (54844134) → gate `…-py-3BuZ2v` (54844135);
  panel `…-panel-KBHuYf` (54844201) → theories `…-7CSktb` (54844206) → m̂ `…-6Jweky` (54844210) and Figure 11 v0
  `…-figure11-k6LMUg` (54844214); induction (10 rounds) `…-induction-A6rDeC` (54844229) after the gate and m̂;
  our Figure 11 `…-figure11-DW5lDI` (54844246) after induction.
- **WRDS pull speed** is set by WRDS: `firm_ratio` ~20-30 min per year and `crsp.msf` ~150-200 s per year
  (full scans per date range), versus seconds for IBES; the pull is split across parallel jobs (resumable).

## WRDS raw pull (finished 2026-12-04)

- **Complete:** all 460 planned chunks (12 tables, 1970–2025 plus `null`) exist once, every file's row count
  matches its `ok` manifest line, and each year's date statistics fall inside that year (checked from parquet
  footers). 543 manifest lines for 460 chunks: parallel jobs pulled some chunks twice, always with the same rows.
- **Empty years:** IBES before 1974–1976 and legacy `crsp.msf` 2025; `crsp.msf_v2` has 2025. Our reading, not
  checked against WRDS docs: IBES coverage starts in the mid-1970s, and the legacy CRSP format stops after 2024.
- **Date columns are stored as text** in all eight dated tables: the panel build must parse them.
- **Where it lives:** `$GROUP_HOME/nnim/theory_induction/data/raw` (3.1 GB, group-readable, snapshotted) is the
  kept copy; `$GROUP_SCRATCH/nnim/theory_induction/raw` is the copy jobs read (Sherlock keeps heavy job I/O off
  `$GROUP_HOME`), purged after 90 days without changes and refreshed from the kept copy when needed.
- Job 54662825 (Compustat alone) failed at connect, before pulling anything: the `wrds` package fell back to its
  username prompt, so the `.pgpass` login did not go through. Cause not found (a missed Duo push or a connection
  limit are guesses). Not resubmitted: job 54661447 pulled `comp.funda` and `comp.fundq` in full.

## Cleanup considered and not done

- **Unit algebra in `UnitsGate`** works on strings, with name allow-lists for exp/log; it gives inconsistent verdicts
  (`log(prc)` passes, `log(square(prc))` fails). Redesigning it as exponent maps plus a nonnegativity flag would
  change gate verdicts, and this gate is a placeholder until the LLM/RF gate exists.
- **Lag mutation parses column names** (`LAG_RE`) instead of using `Column.lag` metadata; works for all 765 Fig A8
  names, would silently no-op on other naming.
- **Frame memory layout** (families stored twice; transposed (m, n) blocks would make window aggregates ~2–8× faster):
  a redesign worth doing before real-data scale, not a cleanup.
- **`rng.choice` on Python lists** (≈45 µs per call): under 1% of per-candidate time today.
- **`Candidate.nodes`, `FitResult.extras`, `eval_r2(params=…)`** are kept although little uses them yet: node counts
  set the Fig 20 size cap, fold-5 predictions feed bootstrap CIs, and fixed params score the published theories.

## Real-data pipeline rulings (2026-12-05; design in `docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md`)

| Area | Decision | Why | Cost if wrong |
|---|---|---|---|
| Panel: firm and sample | IBES ticker is the firm; panel rows need an `ibcrsphist` link at S_t, `shrcd` 10/11, `exchcd` 1–3, F_t[Y_{t+1}] and Y_{t+1} | ZZL's CRSP filters; Table A2 says Y and F cover every panel row | firm and row counts off D1 by the share of IBES firms ZZL-style filters drop |
| Panel: statement date | second snapshot strictly inside (A_t, A_{t+1}), first if only one, none → no row; A_t + 92 days when no later announcement | §2.1 fn 3 | rows near missing snapshots |
| Panel: one snapshot per month | the latest `statpers` in a (ticker, month) | IBES has one statement date per month; duplicates are corrections | none expected |
| Panel: fiscal periods | `pends`/`fpedats` matched by calendar month everywhere | IBES dates fiscal ends inconsistently by a few days | none expected |
| Panel: share basis | every per-share value on S_t's basis via CRSP monthly `cfacshr` (`cfacpr` for prices); missing or non-positive factor = 1 | ZZL's split adjustment applied to every column; daily factors were not pulled | a split inside the statement month mis-scales that row's older values |
| Panel: winsorization | 1/99 within calendar month before lags: consensus per (month, fpi), actuals per announcement month, CRSP over all `msf` rows; counts not winsorized; price 0 = missing | Table A2 notes ("winsorized within month; ΔF not again") | small differences in tails vs the authors' order of operations |
| Panel: winsorization (revised) | each value column winsorized 1/99 within the row's statement month after share-basis conversion (bounds from in-panel rows); ΔF from the winsorized `F_t` and `F_prev`, not again; counts and keys untouched | first real build (run `20261205-014949-panel-S21fDn`): per-series winsorization before conversion left ΔF SD 1.25 (paper 0.16) and R² of F_t on F_{t−1} 0.21 (paper 0.924); the top 1,000 of 439,524 revisions held 98.8% of the variance, 77% of the |ΔF| > 5 rows straddled a CRSP factor change (median ratio 24.5, mostly 2019–2024 reverse splits). Column-level winsorization on the same rows gives SD 0.172, mean −0.0295, R² 0.930 | features differ slightly from a series-level reading in the tails |
| Panel: firm key | IBES ticker (folds, lags, firm counts); D1_firms = 13,969 vs 14,917 (−6.4%, outside ±5%); by (ticker, PERMNO) it is 14,324, median 20 rows | ticker keeps the analyst history together; the paper's count suggests a PERMNO-based key (ZZL) | fold composition and firm counts differ; not expected to move R² |
| Panel: revision count | 439,524 rows with ΔF vs the paper's 405,787 (+8.3%); requiring consecutive quarters gives 435,707, so that is not the cause | unexplained; recorded | slightly more revisions than the paper's sample |
| Panel: coverage runs | a run breaks when consecutive base rows' `pends` are not exactly one quarter apart; gap = round(month step / 3) − 1, floored at 0 (a 4-month step or a step backwards starts a run with gap 0); the fifth Table A1 coverage column is our reading (total history length) | fiscal year-end changes give non-quarter steps the spec doesn't cover | a few runs split at year-end changes |
| Panel: currency | USD or currency not recorded | IBES leaves `curcode` blank on many old US rows | a few non-USD rows if any are unlabeled |
| Panel: links and names | lowest `score`, ties to the lower PERMNO; open-ended missing end dates; latest `namedt` when several `msenames` cover S_t | deterministic choices | rare mislinks |
| Panel: annual clock | year slots = rows whose quarter ends a fiscal year the ticker reports annually; `EPS_annual_b0yr` = latest annual actual announced strictly before S_t; `fe_y` uses FY1 at the previous fiscal year's report row | Table A1 notes | annual columns on firms with irregular annual reports |
| Panel: first rows | a ticker's first row has no anchor: `F_prev`, ΔF and all `_aq_` columns missing | no previous statement date | none |
| Panel: folds | 30% holdout at random (`round(0.3 n)`), the rest dealt across 25 coverage × size quintile cells; size = median raw \|prc\|×shrout before S_t over panel rows (no size ranks smallest) | §A.2 / Fig A1 | fold composition differs from the authors' (expected) |
| Fundamentals | the WRDS firm-ratio suite at monthly lags 1, 2, 3, 6, 12, minus identifiers and the two forward-PEG ratios (they embed analyst forecasts) | stand-in for Table A1's 99 fundamentals × 3 clocks | weaker Ê and m̂ than the paper's; K3 may fall short |
| LLM | OpenRouter `anthropic/claude-sonnet-5.5`, temperature 0.3, prompt caching; prompts extracted from the paper's text into git-ignored `data/prompts/` | the paper names no model; Sonnet 5.5 is the cost/quality middle ($2/$10 per MTok) | theories differ by LLM (expected, a documented replication choice) |
| Prompts | kept out of the public repo | unreleased-paper text | none |
| Figure 11 | CI whiskers from the bootstrap low to high (not ± around the point); the paired test reuses `firm_bootstrap` resamples; display names = dict keys with spaces; published theories in the "induced" group; no admitted-column screen when scoring fixed forms (missing inputs zero-filled) | exact percentile CIs; one resampling code path; the screen could drop family members a fixed form uses | none expected |
| Ê: fiscal quarter | `fqtr` counts from the ticker's fiscal year-end month (nearest annual `pends` in the actuals, December if none) | the panel carries no fiscal year end | a seasonal feature off by a quarter for firms that changed year end |
| Ê: degenerate columns | each fold drops training columns with < 2 distinct finite values (sklearn's binning crashes on them); a fold with no usable column or < 2 training rows is skipped | robustness on small folds | none on real data at full size |
| Ê: threads | fits on < 20,000 training rows use one OpenMP thread (identical predictions; much faster under load) | test speed | none |
| Constant gain | consecutive fiscal quarters = `pends` about one quarter apart (day gap / 91.3 rounds to 1); "non-zero variance" = var(x)/mean(x²) > 1e-12 | handles 52/53-week years; avoids garbage slopes on flat EPS | a few short histories lose their first CG values |
| firm_ratio duplicates | duplicate (permno, month) keeps the first record; all-number text columns count as numeric | a null year chunk can turn a column into text | none expected |
| m̂ rows and stack | m̂ is fit and predicted only on scored rows (in-panel, folds 1–5, finite ΔF); the NNLS stack covers rows every base model predicts; S1 = pooled CV inside folds 1–4 against m̂ (same as `cv_r2` for one linear term) | §A.4; nothing else enters a fit | none |
| Induction | rounds numbered from 1 (seeds `seed + 100 r + k`); the proposer sees fitted constants to 4 significant digits; each distinct bound function is refit once per round, non-finite marginal R² dropped; a bound function outside the candidate's class may still be selected ("every bound expression that parses", C.4); `search_<r>.json` checkpoints the search before projection; names `R<r> <theory id>`; a budget stop exits 3 after the summary; one BLAS thread | resumable, auditable rounds | per-round refits run serially (could take tens of minutes on real data; not measured) |
| RF gate speed | `RFGate.p_bind` walks the forest's trees as flat arrays and reuses sklearn's fitted sigmoid calibrators: ~1.2 ms per genome vs ~90 ms through `predict_proba` (2,500 trees, one row at a time); bit-identical on 300 rows, and `train_rf_gate` checks agreement on 50 rows and raises if they differ | the search calls the gate once per genome, tens of thousands of times per round | none while the guard holds (an sklearn upgrade that changes internals fails loudly) |
| Labels | fitted numbers to 4 significant digits; when several spines fit, the fewest slots wins; a slot used twice must repeat the same variable and unary ops (`dead` width free); bound-back examples de-duplicated by class; `label_fills.py` fits on a 20,000-row subsample and writes the admitted vocabulary beside the labels so `train_gate.py` builds the same features | consistent with the search's restricted vocabulary | spend can exceed `--budget` by the calls in flight (≤ threads × one call's cost); `LLMClient` counters are not locked across threads |
| LLM client | `calls` counts paid responses (not retries); the budget is per client instance; cache files store the system prompt's sha256, the user message, reply, usage and cost (atomic writes); a missing `content` caches as "" and counts as malformed | auditability; no duplicate spend on reruns | a budget split across processes needs one client per process with its own cap |
| `.env` reading | only `OPEN_ROUTER_KEY` is read (last non-empty line wins, as a shell reads it); `scripts/sherlock secrets` sends only that line | `.env` also holds the user's Stanford and WRDS passwords; they never leave the laptop | none |
| Shape match | any constant subtree (incl. a negated number) maps to `c`; `+`/`*` operands sorted | "constants free, variable order free" (§C.3) | slightly more generous than a literal reading |
| firm_ratio columns | our pull has 98 columns: 81 numeric ratios (incl. industry codes, `mktcap`, `price`, `ret_crsp`) and no forward-PEG columns, so the PEG exclusion is a no-op | checked from the parquet schemas on Sherlock | none |
| T3 constants | not checked against our fits on folds 1–4: Table A16 constants are fold-5 refits | different estimation samples | — (a fold-5 refit check can be added) |

- Subagents in worktrees cannot run `scripts/eval` (a guard blocks commands containing "eval"); the main agent runs
  every eval in the subagent's tree before accepting. One subagent tried a wrapper script around the guard; the
  permission classifier denied it, and it reported the attempt.
- **Final run, prepared (2026-12-05).** Induction writes to the fixed directory `$WORK/derived/induction`
  (`/scratch/groups/tdesilva/nnim/theory_induction/derived/induction`), so it resumes round by round. Round 1 runs
  first with a $2 cap (validates real-data LLM projection; ~$3.75 left on the OpenRouter account), chained after m̂
  run `20261205-153700-mhat-3qPRHS` with the gate from run `20261205-153643-py-ZF7Fpu` (1,318 labels; held-out AUC
  0.887, accuracy 0.803 vs the paper's 0.959/0.867). After the credit top-up, the final run is the same command with
  `--rounds 10 --budget 15`, then `figure11 --theories $WORK/derived/induction/theories.json` on the same panel.
- **Final run, result (2026-12-05).** Induction run `20261205-200016-induction-LHSPxO` (job 54865343, 2:13, 8.0 GB of
  32G, $1.47 over 171 LLM calls) kept 5 theories and stopped at round 6 (marginal R² −0.0001 < 0.001). Our Figure 11
  (run `20261205-200021-figure11-02J9dS`, fold 5, 62,100 rows, 1,882 firms): five known combined 0.183; sticky 0.168;
  R1 = `theory_sticky_q_b0qtr` itself (0.168, the paired test is trivially 0); R3 bounded error persistence 0.083,
  R2 worst-recent-return drawdown 0.083, R4 revision momentum 0.066, R5 annual consensus excess 0.018. R2–R5 are
  close relatives of the paper's worst recent return, saturating error correction, rolling-target momentum and
  stale forecast level.
- **Why R1 is plain sticky (diagnosed 2026-12-05, run `20261205-223321-figure11-6cd1wd`).** Two causes. (1) Round 1's
  search frontier scored 0.35–0.39 on its 8,000-row subsample, but the same forms refit on all fold 1–4 rows give
  ~0.27, the same as plain sticky (0.274). The subsample winners of 268k candidates are overstated, so the frontier
  sent to the proposer was mostly noise around sticky. (2) The real headroom over sticky is small on our data. On
  fold 5 vs ΔF, every gated sticky form we tried is within 0.006 of sticky (0.168):
  - the best, a dead-zone self-gated sticky, scores 0.174 (+0.006, CI [−0.003, 0.016], p = 0.26);
  - the paper's own sticky-unless-bad-news, refit, scores 0.172 (+0.004; paper +0.016);
  - the small check's stale-ŷ-gated sticky scores 0.169.

  The small check's +0.08 gain over sticky on m̂ came from the older, weaker Ê (sticky alone 0.229 on m̂ then, 0.274
  now).
- **Ruling: rescore the search's top candidates on all rows (`GAConfig.rescore_top`, adopted 200 per restart).** After
  each search, the 200 best kept candidates by subsample score are refit and scored on every fold 1–4 row, and the
  frontier and best come from those scores. This closes the known gap above (elites not re-scored) and puts the
  restarts' different subsamples on one scale. Cost if wrong: about 600 extra full-row fits per round, measured on
  the next run.
- **Figures 12–14 (built 2026-12-05, commit bb9c419; definitions from the Fig 12–14 notes and Table A17).**
  - **Fig 12 marginal R²:** induced = R²(five known + theory) − R²(five known); known = R²(all five) − R²(union of
    the other four's terms). A term set identical to the five known is scored once, so FIRE's marginal is exactly 0
    (nested by diagnostic).
  - **Fig 14 greedy order:** "alone" picks by pooled out-of-fold R² within folds 1–4; "on known" picks by in-sample
    R² on folds 1–4. The paper uses the two different criteria; we copy them.
  - **Constants:** each step refits the union's inner constants jointly from each theory's own starting values, not
    from the previous step's fit. This keeps every step equal to `eval_r2` of that union.
  - **Runtime:** estimated, not measured: ~1–2 h on real data for 5 induced theories, ~7–13 h for the paper's ten.
    `jobs/figure11.sbatch` now has a 24 h limit.
  - **Tests:** the greedy-path and end-to-end script tests run in the slow suite (fast suite budget 2 min).
- **Our Figure 11 (rescored rerun, 2026-12-06).**
  - **Induction:** run `20261205-225439-induction-dkSI1F`, job 54876718: 6:55 wall, 28.4 GB peak, $2.09 over 230 LLM
    calls, all 10 rounds kept. Round 1 is a new theory: the forecast moves against the excess of a large recent
    second-year annual revision over the sticky partial adjustment (marginal R² vs m̂ 0.357, against 0.274 for plain
    sticky).
  - **Figure 11:** run `20261205-225444-figure11-PBZGB5`, fold 5: R1 0.174 [0.146, 0.200] vs sticky 0.168, a gain of
    +0.006 [−0.007, 0.019], p = 0.39 (paper +0.016 [0.010, 0.022]). Other induced theories alone score 0.015–0.091.
    The five known combined score 0.183 (paper 0.218).
- **Figures 12–14 on the first final run and on the paper's ten (runs `20261206-002110-figure11-VYVY4l` and
  `20261206-002113-figure11-dQ5gD6`).**
  - **Fig 14 / T5:** induced theories alone reach 0.255 (our 5) and 0.249 (the paper's 10 on our data); paper 0.275.
    m̂ on fold 5 is 0.320 (paper ~0.39), so the gap closed is 52% and 48% (paper 32.5%). Our gap is smaller because
    our m̂ is weaker.
  - **Fig 12 / T6:** induced theories with a marginal R² CI above 0: 4 of 5 (ours) and 5 of 10 (the paper's).
  - **Fig 13 / T7:** mean pairwise correlation, induced 0.16 / 0.10 vs known 0.26 (paper 0.17 vs 0.47).
  - **K5:** adaptive + rational 0.075 (paper 0.135); + sticky 0.179 (paper 0.212).
  - **Runtime:** Fig 14 took 73 min for 5 theories and 5.9 h for 10 (estimate was 7 h).
- **Why rational expectations (FIRE) scored ~0 (diagnosed 2026-12-06; exploration runs `20261206-181453-py-mbXcru`,
  `20261206-182026-py-2xDFdY`).**
  - **Not the consensus input.** The Zhang–Zhu–Linnainmaa package feeds the analyst consensus into its earnings
    forecast. The paper's Ê is "forecast-blind" (its variable list for the LLM context, Table A4 notes), so our
    choice already matches the paper.
  - **The cause is a share-basis bug.** A missing CRSP factor counted as 1 (`panel.py` CRSP grid; `yhat.py`
    `_cfac`). The 1.9% of rows with a basis change between consecutive quarters had FIRE SD 89.5, against 0.23
    elsewhere. Example: CYTX, previous factor 0.000009, current one missing, so the lagged Ê was multiplied by
    111,111.
  - **The lagged Ê is broken on those rows.** Ê_{r−1} correlated only 0.53 with the lagged consensus, against 0.93
    for the current Ê.
  - **Winsorizing FIRE alone** at 1/99 within month lifts its fold-5 R² from 0.006 to 0.063 (paper ~0.108).
- **Ruling (2026-12-06): a missing share factor takes the entity's nearest known factor** (PERMNO × month in the
  panel; ticker × statement in `yhat`): the previous known one, else the next, else 1. A missing factor is not a
  split. Evals in commit 3ee7c30. Cost if wrong: a genuine split inside a factor gap is converted at the wrong
  month (rare).
- **The share-factor fix did not move FIRE (2026-12-06; theories run `20261206-183952-theories-9FlsPy`, exploration
  runs `20261206-195100-py-ElDFrE`, `20261206-195321-py-Z7coB5`).**
  - **Scores:** FIRE fold-5 R² 0.0068 (was 0.006), sticky 0.168, all five 0.183. FIRE SD on rows with a basis change
    fell from 89.5 to 7.25 (0.23 elsewhere).
  - **The remaining outliers are genuine reverse splits** (penny stocks; factor ratios 22 to 570). The lagged Ê,
    converted to the new basis, reaches −434 when the month's in-panel 1% bound for F_prev is about −1.3.
  - **Why only these columns escape the clip.** The panel clips every value column within its statement month after
    conversion, and Ê is trained on those clipped targets. The `yhat_q_*` and `theory_*` lag columns are converted
    after that step and were never clipped.
- **Ruling (2026-12-06): every `yhat_q_*` and `theory_*` column is winsorized within the statement month.**
  - **Rule:** the panel's value-column rule (Table A2 notes): 1%/99% linear quantiles of the month's in-panel rows,
    applied to every row of that month, after the basis conversion. It is the default of `yhat_columns` and
    `theory_columns`.
  - **Constant-gain** keeps its pooled 1/99 clip (§A.5) first.
  - **Expected effect (exploration run):** FIRE fold-5 R² from 0.007 to about 0.063 (paper ~0.108).
  - **Cost if wrong:** the paper may handle these rows another way (e.g. drop them); the clip touches about 2% of
    each column's values.
- **Ruling (2026-12-07, the user's choice): Table A1's "99 fundamentals" are built as 95.** These are ZZL's 67
  ratios, its 26 per-share values, and CRSP ret and prc (design: `docs/superpowers/specs/2026-12-07-table-a1-fundamentals-design.md`).
  - **Why the paper's count is unreliable:** ZZL's feature lists reach 99 only with its 4 macro series
    (`01_Preprocess.ipynb` cells 26-27, `04_RF_variants.ipynb` cell 10), but paper fn 2 says the paper uses no macro
    data.
  - **Rejected alternatives:** making up the count from CRSP columns ZZL merged but never used as features
    (`shrout`, `ME`, `prc_l1`, and `bh1m`, whose newest lag is the return over the statement month, i.e. look-ahead).
  - **Also dropped:** the 15 firm-ratio extras (`be`, `pe_op_basic`, `pe_op_dil`, `ret_crsp`, `price`, `mktcap`,
    `gsector`, `ffi5`..`ffi49`).
  - **Cost if wrong:** 3-4 mostly redundant variables (102-136 monthly columns) we lack.
- **Ruling (2026-12-07): ZZL's per-share formulas are used verbatim and are split-invariant.**
  - **Formulas:** they are evaluated on month d's ratios and on month d's |prc| converted to the row's basis
    (cfacpr), then clipped 1/99 within the statement month over in-panel rows.
  - **The four 1/price formulas:** under the verbatim formulas, `ebit_p`, `evm_p`, `invcap_p` and `c_equity_p` scale
    with 1/price. Converting the price first handles them; one price-direction factor would square the split.
  - **Cost if wrong:** if the paper corrected ZZL's two apparently inverted formulas, 4 variables differ.
