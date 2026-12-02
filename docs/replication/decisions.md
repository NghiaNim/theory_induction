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

## Known gaps (deferred, from the whole-branch review)

- No process-parallel evaluation (`n_jobs > 1` raises): real-data searches need it or a bigger machine.
- Threshold grid uses interpolated quantiles: on 2-valued data, duplicate partitions and an always-on cut.
- `price_trend` should fix k = 4 (Table A14); `saturating_error_correction` omits the free decay constant on
  `WALK__fe_q` (Table A16 note); rational-update volatility member count k vs k+1 (Tables A14 vs A6) undocumented.
- Damped spines: c1 not identified separately from the outer β; report β·c1 and c2/c1 for comparison with Table A16
  and for the LLM proposer.
- Search scores on an 8k–20k row subsample; elites are not re-scored on all search rows before choosing the best.
- `UnitsGate` treats returns as distinct from unitless (Fig A4 calls them unitless).
- `GAConfig.max_unary` is ignored (the module constant 2 is used).
- Gate is evaluated before the cache lookup (costly once it is an RF).
- Deeply nested LLM output can raise `RecursionError` instead of `ExprSyntaxError`.
- Parent `Frame` caches float64 copies of every column it touches, with no eviction (~1.2 GB at 285k × 521).
- float32 storage of whole-cent values can flip inclusive thresholds exactly at the cut.
- `eval_r2` has no row mask (the paper scores only rows where m̂ is defined).
- `agg_std`/`agg_range` with one finite member return NaN where the paper's renormalized formula gives 0.
- The second coordinate sweep can try decay values above the bound before clipping.
- Synthetic distractor columns are iid per row, and `numup` can exceed `numest`.
