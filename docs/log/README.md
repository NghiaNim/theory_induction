# Work log

A dated, append-only record of the work on this replication: what was done, why, what came out, and where the
evidence is. It complements `docs/replication/decisions.md` (the rulings and their costs) and the designs and plans
under `docs/superpowers/`; the log says when and in what order things happened and how they turned out.

## Convention

- One file per calendar day, `YYYY-MM-DD.md`, in US Pacific time (the time zone of the commits). A day with no work
  has no file.
- Append new entries at the bottom of that day's file; don't rewrite earlier entries. If one turns out wrong, add
  a later entry that corrects it and says so.
- Each entry has a heading (with an approximate local time) and covers:
  - **Done:** what was done and why (the request or problem behind it).
  - **Results:** numbers with their source (R², wall times, run outcomes, test counts, row counts).
  - **Decisions:** what was decided, with a pointer to `docs/replication/decisions.md` where it is recorded there.
  - **Open:** what was left unresolved, if anything.
  - **Evidence:** commit hashes, run IDs (e.g. `20261203-231208-synthetic-N1hHf8`), Sherlock job IDs, file paths.
- Run directories under `results/` are local and git-ignored; run IDs and job IDs identify them on Sherlock
  (`$GROUP_SCRATCH/$USER/theory_induction/runs/<run id>/`).
- The repo is public: no secrets, passwords, API keys, IP addresses, email addresses, machine hostnames, or WRDS
  rows (aggregate row counts only). The paper is cited by table and figure number, not quoted.
- Anything that can't be tied to a source is left out or marked "(not verified)".

## Index

| Day | Summary |
|---|---|
| [2026-12-01](2026-12-01.md) | Read the paper and wrote the replication requirements; built workstream 1 (formula engine, fitting protocol, spine search, planted synthetic panel) test-first; an independent review found two critical bugs, both fixed. |
| [2026-12-02](2026-12-02.md) | First push, polish pass (fast suite 51 s to 15 s, slow 40 min to 11 min) and `main` at `1c4bd14`; LLM cost breakdown and WRDS account questions; own WRDS account; the eval loop (`scripts/eval`) designed and built. |
| [2026-12-03](2026-12-03.md) | Sherlock set up (Python in a digest-pinned Apptainer image, `scripts/sherlock`, headless jobs); first synthetic runs incl. the 200 x 1 baseline over 8 seeds; WRDS access verified (12/12 tables); search-budget experiment pre-registered and launched; WRDS raw pull built and started. |
| [2026-12-04](2026-12-04.md) | Parallel candidate evaluation (identical results); BLAS-thread bug found and fixed; core sweep and phase breakdown (search 5.2x on 8 workers); 500 x 3 adopted as the search budget, 200 x 3 failed on fresh seeds; WRDS raw pull verified complete (460/460 chunks); automatic job sizing built and validated (203 s vs 182 s estimated). |
| [2026-12-05](2026-12-05.md) | Goal set to the full pipeline and our own Figure 11; this work log created; real-data pipeline designed with evals for every stage (1-7); panel build, Ê and theory columns, Figure 11 scoring and LLM client accepted, panel build submitted; long-run core experiment pre-registered and submitted (3 arms); `secrets` limited to `OPEN_ROUTER_KEY`, agent worktrees kept out of pushes; LLM spending capped at $5 pending a budget; pipeline jobs right-sized and 8- vs 12-core long runs read (1.37x); scribe agent and Stop hook built; real-data jobs read (m-hat, Figure 11 v0 with 4 of 10 theories passing, labeling pilot, Ê exploration); long-run core experiment final (8.62x at 12 cores) and sizing refit; LLM extension blocked pending budget approval; gate trained on the 124 pilot labels (held-out AUC 0.875); no-spend induction search submitted; Stage 2b Table A1 lag-window features added; Stage 1b Table A1 coverage variables added; Ê window features validated (sticky 0.118 to 0.148), first real-data induction search read, $45 LLM budget approved and the full chain (labels, gate, panel, theories, m-hat, induction, Figure 11) submitted; the chain partly failed (labels out of OpenRouter credits at $26.73 total spend, theories timed out at 45 min), time limits fixed and the no-spend jobs resubmitted; gate trained on 1,318 labels (held-out AUC 0.887, below the paper's 0.959), OpenRouter account nearly out of credits (top-up requested), round-1 induction and a preliminary Figure 11 chained.; OpenRouter topped up ($203.75), Stage 2 rerun with window features (sticky pooled-CV 0.147, Figure 11 v0 refresh), FIRE diagnosed as a known gap not a matching bug, observability spec and watcher-agent rule added; m-hat on 3,510 features cancelled at 2 h 38 min (first base model 5,376 s), limit raised to 8 h, small-scale induction check and final-run m-hat resubmitted; observability accepted, small-scale induction check passed (preliminary Figure 11: induced minus sticky +0.008, p 0.076), earlier m-hat attached to skip a 5 h wait, final 10-round chain submitted; final chain finished (5 theories, round 1 is plain sticky, so induced minus sticky is 0.0000), 3,510-feature m-hat read (K3 0.3495, not used), round-1 diagnosis (subsample overfitting plus little headroom over sticky) and a rescoring fix (`rescore_top`) accepted (471 fast, 4 slow passed) and the induction rerun with rescoring and a chained Figure 11 submitted; evals for Figures 12-14 (T5-T7, K5) written and pinned while the rerun runs. |
| [2026-12-06](2026-12-06.md) | Figures 12-14 implemented and accepted (475 fast tests passed), rulings recorded; SSH outage 23:22-00:19 with jobs unaffected; Figures 11-14 submitted on the first final run's theories and with `--published`; rescored induction rerun read through round 2 (round 1 marginal R2 0.3569 vs 0.274 for plain sticky); rerun finished (10 rounds, $2.09) and our Figure 11 produced (best induced minus sticky +0.0058, p 0.391, paper +0.016), Figures 12-14 read on the first run's 5 theories (gap closed 52%) and on the paper's ten (48%), ten-theory Figures 11-14 submitted.; Figure 11 restyle evals written (horizontal bars, paper's style, `--redraw`) and the reasons our results are weaker than the paper's laid out; Figure 11 redrawn as horizontal bars (`--redraw`), and FIRE's ~0 score traced to missing share factors counted as 1 (fix evals and ruling recorded); share-factor fixes accepted (missing factor carries the nearest known one; unlinked rows report NaN) and the panel → theories → m̂ → induction → Figure 11 rebuild chain submitted.; rebuild theories read (FIRE fold 5 still 0.0068, sticky 0.168 and all-five 0.183 below target), remaining FIRE outliers traced to genuine reverse splits escaping the panel's clipping, winsorization eval and ruling committed, pending induction and Figure 11 cancelled. |
