# Job Sizing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> In this project the main agent writes every eval (Task 0) and one implementer subagent makes them pass (Tasks 1-3,
> in order, one worktree); see the eval loop in `~/.claude/CLAUDE.md`.

**Goal:** `scripts/sherlock plan`, `submit --auto` and `calibrate` choose cores, time and memory for synthetic runs
from a measured model, and every auto-sized run records its estimate in `meta.json`.

**Architecture:** `scripts/job_sizing.py` (standard library only) holds the model, the policy and the calibration
fit, and talks to `scripts/sherlock` (bash) through a small line protocol. The bash script parses sbatch options,
submits, and collects `meta.json` + `sacct` rows for calibration. Parameters live in `jobs/sizing.json`
(committed data, written by the main agent and later by `calibrate`).

**Tech Stack:** bash 3.2 (macOS), Python 3.12 standard library (argparse, json, math, dataclasses), pytest via
`scripts/eval`.

**Spec:** `docs/superpowers/specs/2026-12-04-job-sizing-design.md`

## Global Constraints

- Policy values (spec): efficiency floor **0.50**; at most **16** cores; arrays minimize finish time on the free
  cores, default **160** (`tdesilva` total); time = **1.5 x estimate + 10 min**; memory = **1.3 x (1.5 GB + 0.35 GB
  per worker)**; at 16+ cores, workers = cores - 1.
- Time limits stay at or under **7 days** (maximum of `tdesilva` and `normal`, `sh_part` 2026-12-04). A longer
  estimate is an error (exit 2, nothing submitted), never a silent cap.
- Only `synthetic` has a model. Other jobs (`setup`, `wrds_pull`) keep their `#SBATCH` defaults with a one-line note.
- Options the caller gives win: `-c/--cpus-per-task`, `-t/--time`, `--mem/--mem-per-cpu` are kept and only the
  missing ones are computed (the estimate uses the given cores).
- `--auto` and `--free N` belong to `scripts/sherlock` and never reach sbatch; `--free` without `--auto` is exit 2.
- `scripts/sherlock plan` needs no SSH connection.
- `job_sizing.py` runs with `${SHERLOCK_PYTHON:-$root/.venv/bin/python}`, standard library only.
- Tests override the model with `SHERLOCK_SIZING=<path>` (default `$root/jobs/sizing.json`).
- Implementers never edit eval files or `jobs/sizing.json`.

## Rulings (where the spec left a choice)

- **Seconds per generation, not per fit.** From wall times only their product is identifiable; one generation is
  ~108 fits on the full vocabulary. `calibrate` refits `fixed_s` (the spec's S) and `seconds_per_generation`.
- **One fixed cost** (panel + final scoring) instead of `scoring(c)`: the 55 s vs 45 s difference is below
  run-to-run noise (synthetic 30-generation runs vary by more than 20 %).
- **Speedup keyed by workers** at measured points; for explicit cores between points, the largest measured point
  at or below the worker count (a longer estimate, so a safe time limit).
- **Waves = ceil(tasks / min(throttle, floor(free / c)))**, not ceil(tasks x c / free): the scheduler runs whole
  tasks; the two agree whenever c divides the free cores.
- **Population scales linearly:** work x pop / 60 (our inference: new candidates per generation grow with pop).
- **Weighted least squares with weights 1/T^2** (relative error), so 5-minute and 3-hour runs count alike;
  `fixed_s` clamped at 0.
- **`--jobs` in job ARGS is refused** under `plan`/`--auto` (exit 2): the plan sets the worker count.

## Review Focus

1. Abbreviated or `=`-joined job options (`--gen 500`, `--generations=500`) must size a 500-generation run, or the
   time limit kills it. Task 1 `test_job_args_abbreviations_and_equals`.
2. An explicit `--time` below the computed limit is kept, with a warning. Task 1 `test_cli_explicit_options_win`,
   Task 2 `test_submit_auto_keeps_explicit_options`.
3. Array specs other than `A-B` (`1,3,5`, `0-15:2`, `0-31%4`), and malformed ones, which exit 2. Task 1 `test_parse_array`.
4. An estimate over 7 days submits nothing. Task 1 `test_time_limit_format_and_cap`, Task 2 `test_submit_auto_too_long_submits_nothing`.
5. Calibrating over pending, failed and cancelled tasks and other jobs' runs: they are ignored. Task 3
   `test_calibrate_ignores_unfinished_and_other_jobs`.

## The model (exact)

From the job ARGS of a `synthetic` run: rounds R, generations G, restarts K, pop P, vocab V (defaults are
`ExperimentConfig()`'s).

- work units `U = R x K x (G + 1) x P / 60`
- workers `w(c) = c - 1 if c >= 16 else c`; speedup `s(w)` = the table's value at its largest key `<= w`
- `T(c) = fixed_s + seconds_per_generation x U / s(w(c))`; efficiency `E(c) = T(1) / (c x T(c))`
- memory `ceil(mem_factor x (base + per_worker x w(c)))` GB, as `NG`
- time limit = `time_factor x T(c) + time_pad_s`, rounded up to the minute, as `HH:MM:SS` (`D-HH:MM:SS` from 24 h);
  over `max_time_s` raises `SizingError`
- candidate cores: each speedup key `k` gives `c = k + 1 if k >= 15 else k`, kept if `c <= max_cpus`
- **single run:** the largest candidate with `E(c) >= efficiency_floor` (c = 1 always qualifies)
- **array** of n tasks, throttle t (or none), free F: `per_wave(c) = min(t or n, floor(F / c))`, infeasible if 0;
  `finish(c) = ceil(n / per_wave(c)) x T(c)`; the smallest finish wins, ties go to the smaller c
- no entry for the job or the vocab: no plan (`choose` returns None)

`jobs/sizing.json` (written in Task 0):

```json
{"policy": {"efficiency_floor": 0.5, "max_cpus": 16, "free_cpus": 160, "time_factor": 1.5, "time_pad_s": 600,
            "mem_factor": 1.3, "max_time_s": 604800},
 "jobs": {"synthetic": {"speedup": {"1": 1.0, "2": ..., "4": ..., "8": ..., "12": ..., "15": ...},
                        "mem_gb": {"base": 1.5, "per_worker": 0.35},
                        "vocab": {"full": {"fixed_s": ..., "seconds_per_generation": ..., "runs": ...,
                                           "calibrated": "2026-12-04"}}}}}
```

## Line protocol (`job_sizing.py plan --format submit`)

`plan [--model PATH] [--format text|submit] [--array SPEC] [--cpus N] [--time T] [--mem M] [--free N] -- JOB [ARGS...]`
(`--cpus/--time/--mem` mean "the caller gave this"; `--mem` stands for `--mem-per-cpu` too). `text` prints a table
(cores, workers, estimate, efficiency, and for arrays waves and finish time), the chosen row, and one line
`sbatch: --cpus-per-task=C --time=T --mem=M` listing only the computed options. `submit` prints the same text as
`SAY <line>`, then `OPT <option>` per computed option, `ARG <arg>` per added job arg (`--jobs`, `15` at 16 cores) and
one `META <json>` (`null` without a model; else keys `cpus, workers, tasks, estimate_s` (rounded to whole seconds), `efficiency`
(3 decimals), `time, mem, rule, model`). Exit 0 ok (with or without a model), 2 `SizingError` (message on stderr).

---

### Task 0 (main agent): evals and model data

- [ ] Measure search speedup at 1, 2, 4, 8, 12, 15 workers on one Siena node (job 54729909); fit `fixed_s` and
      `seconds_per_generation` for `full` from the run history with the Task 3 rule; write `jobs/sizing.json` and
      the "Job sizing model" section of `docs/replication/decisions.md` with every number's source.
- [ ] Write `tests/test_job_sizing.py` (Tasks 1, 3) and the Task 2 tests in `tests/test_sherlock_script.py`.
- [ ] `/eval tests/test_job_sizing.py tests/test_sherlock_script.py`: new tests fail for "no module/command", old
      ones pass. Commit the eval files and `jobs/sizing.json`; `scripts/eval pin`.

Fixture model used by the tests (`FIXTURE`): policy as above; synthetic speedup
`{"1": 1.0, "2": 2.0, "4": 3.5, "8": 5.0, "12": 5.0, "15": 4.0}`; mem 1.5 + 0.35; vocab `full` only, `fixed_s` 50,
`seconds_per_generation` 4.0. Shapes: `S30 = Shape(2, 30, 1, 60, "full")` (U = 62),
`S500 = Shape(2, 500, 3, 60, "full")` (U = 3006).

### Task 1: model and policy

**Files:** Create `scripts/job_sizing.py`. Tests: `tests/test_job_sizing.py` (imported by path, registered in
`sys.modules` as `tests/test_wrds_pull.py` does).

**Interfaces (produces):**
- `class SizingError(ValueError)`
- `@dataclass(frozen=True) class Shape: rounds: int; generations: int; restarts: int; pop: int; vocab: str`
- `SYNTHETIC_OPTIONS: tuple[str, ...]`: every long option of `scripts/run_synthetic_experiment.py`, spelled with
  its dashes (`"--firms"`, …), without `--help`
- `load_model(path=REPO / "jobs" / "sizing.json") -> dict`
- `parse_job_args(job: str, args: list[str], *, allow_jobs: bool = False) -> Shape | None` (None: job without a
  model; `--jobs` raises `SizingError` unless `allow_jobs`, which `calibrate` uses)
- `parse_array(spec: str) -> tuple[int, int | None]`: (tasks, throttle)
- `workers(cpus: int) -> int`; `estimate_s(model, job, shape, cpus) -> float`; `mem_gb(model, job, cpus) -> int`;
  `time_limit(model, estimate: float) -> str`
- `@dataclass(frozen=True) class Plan: cpus: int; workers: int; tasks: int; estimate_s: float; efficiency: float;
  time: str; mem: str; job_args: tuple[str, ...]; rule: str`
- `choose(model, job, shape, *, tasks=1, throttle=None, free=None, cpus=None) -> Plan | None`
- `main(argv: list[str] | None = None) -> int`, subcommand `plan` (protocol above)

- [ ] **Evals (Task 0 wrote them):**
  - `test_estimate_and_efficiency`: `estimate_s(F, "synthetic", S30, 1) == 298`, `(…, 4) == approx(50 + 248 / 3.5)`;
    pop 120 doubles the work: `estimate_s(F, "synthetic", replace(S30, pop=120), 1) == 546`.
  - `test_single_run_policy`: `choose(F, "synthetic", S30).cpus == 4` (E(4) = 0.616, E(8) = 0.374);
    `choose(F, "synthetic", S500)` gives cpus 8, time `"01:12:00"`, mem `"6G"`, `job_args == ()`.
  - `test_explicit_cpus`: `choose(F, "synthetic", S500, cpus=6)`: estimate `approx(50 + 12024 / 3.5)`, mem `"5G"`,
    time `"01:38:00"`; `cpus=16`: workers 15, estimate 3056, mem `"9G"`, `job_args == ("--jobs", "15")`.
  - `test_array_policy`: 30 tasks of S500 on 32 free cores gives cpus 1 (12,074 s beats c = 2's 2 x 6,062 s); 8 tasks
    on 160 gives cpus 8 (tie with 12 goes to the smaller); throttle 2 on 8 tasks gives cpus 8.
  - `test_time_limit_format_and_cap`: `time_limit(F, 2454.8) == "01:12:00"`, `time_limit(F, 100000) == "1-17:50:00"`,
    `time_limit(F, 402800) == "7-00:00:00"`, `time_limit(F, 402801)` raises `SizingError`.
  - `test_memory_formula`: `mem_gb(F, "synthetic", c) == ceil(1.3 * (1.5 + 0.35 * workers(c)))` for every candidate.
  - `test_parse_array`: `"0-7"` gives (8, None), `"8-15"` (8, None), `"1,3,5"` (3, None), `"0-15:2"` (8, None),
    `"0-31%4"` (32, 4), `"0-3,10-11%2"` (6, 2); `""`, `"x"`, `"5-2"`, `"0-7%0"` raise `SizingError`.
  - `test_job_args_defaults_match_experiment_config`: `parse_job_args("synthetic", [])` equals `Shape` from
    `ExperimentConfig()` (rounds, ga.n_generations, restarts, ga.pop_size, vocab).
  - `test_job_args_abbreviations_and_equals`: `["--gen", "500", "--restarts=3", "--vocab", "full", "--seed", "4"]`
    gives `Shape(2, 500, 3, 60, "full")`; `--jobs 4` and `--foo 1` raise `SizingError`; `parse_job_args("setup", [])`
    is None.
  - `test_synthetic_options_match_the_script`: the `--x` options in `run_synthetic_experiment.py --help` (minus
    `--help`) equal `set(SYNTHETIC_OPTIONS)`.
  - `test_no_model_for_vocab`: `choose(F, "synthetic", replace(S30, vocab="restricted"))` is None.
  - `test_committed_model_measured_cases`: with `load_model()`, S30 gets 2 or 4 cores, S500 gets 8, and an 8-task S500
    array on 160 free cores gets the argmin of `ceil(8 / min(8, 160 // c)) * estimate_s(...)` (ties: smaller c).
  - `test_cli_submit_protocol`: `main(["plan", "--model", F_PATH, "--format", "submit", "--", "synthetic", "--vocab",
    "full", "--generations", "500", "--restarts", "3"])` returns 0 and prints exactly the `OPT` lines
    `--cpus-per-task=8`, `--time=01:12:00`, `--mem=6G`, no `ARG`, one `META` whose json has cpus 8, estimate_s 2455;
    every other line starts with `SAY `.
  - `test_cli_explicit_options_win`: adding `--cpus 6 --time 00:30:00 --mem 4G` leaves no `OPT` lines, and a `SAY`
    line contains `below` (00:30:00 is under the computed 01:38:00).
  - `test_cli_no_model_and_errors`: job `setup` returns 0, `META null`, a `SAY` line contains `no sizing model`;
    `--vocab full --generations 1000000` returns 2 with `7 days` on stderr; `--array 5-2` returns 2.
  - `test_cli_text`: `--format text` output has the line `sbatch: --cpus-per-task=8 --time=01:12:00 --mem=6G`.
- [ ] **Implement** `scripts/job_sizing.py` to the interfaces and the model above. Parse job ARGS with an argparse
      parser that declares every `SYNTHETIC_OPTIONS` entry (so abbreviations resolve as the real script's do) and
      turns argparse errors into `SizingError`.
- [ ] `scripts/eval tests/test_job_sizing.py -k "not calibrate"` passes; `scripts/eval` passes.

### Task 2: `scripts/sherlock plan` and `submit --auto`

**Files:** Modify `scripts/sherlock` (usage header, `parse_submit`, `cmd_submit` meta, dispatch). Tests: new tests in
`tests/test_sherlock_script.py`, all with `SHERLOCK_SIZING` pointing at a file holding `FIXTURE`.

**Interfaces:** consumes `job_sizing.py plan --format submit`. Produces: `plan [--free N] [SBATCH_OPTS...] JOB
[ARGS...]`; `submit --auto [--free N] [SBATCH_OPTS...] JOB [ARGS...]`; `meta.json` key `"sizing"` (the `META` json,
or `null` without `--auto`). Bash maps the caller's `-c/--cpus-per-task`, `-t/--time`, `--mem/--mem-per-cpu`,
`-a/--array` (all four spellings: `-x V`, `-xV`, `--opt V`, `--opt=V`) to the protocol's flags.

- [ ] **Evals (Task 0 wrote them):**
  - `test_plan_needs_no_connection`: `SHERLOCK_LOCAL` unset, `SHERLOCK_HOST=no-such-host.invalid`; `plan synthetic
    --vocab full --generations 500 --restarts 3` exits 0 and prints `--cpus-per-task=8 --time=01:12:00 --mem=6G`.
  - `test_submit_auto_sets_cpus_time_mem`: the sbatch call carries `--cpus-per-task=8`, `--time=01:12:00`,
    `--mem=6G` once each and no `--auto`; `meta.json` has `sizing.cpus == 8`, `sizing.estimate_s == 2455`, and
    `sbatch_opts` without `--auto`.
  - `test_submit_auto_keeps_explicit_options`: `submit --auto --cpus-per-task 6 --time 00:30:00 synthetic …` calls
    sbatch with `--cpus-per-task 6` and `--time 00:30:00` only once each, computed `--mem=5G`, and stdout says `below`.
  - `test_submit_auto_array_uses_free_cores`: `submit --auto --free 32 --array 0-29 synthetic …` gives
    `--cpus-per-task=1`; no `--free` or `32` before the job script in the sbatch argv.
  - `test_submit_auto_16_cores_runs_15_workers`: `submit --auto -c 16 synthetic …`: job args end `--jobs 15`, and
    `meta.json` `args` include them.
  - `test_submit_without_auto_records_null_sizing`: plain submit: `"sizing": null`, no computed options.
  - `test_submit_auto_too_long_submits_nothing`: `--vocab full --generations 1000000` exits 2, no sbatch call, no run dir.
  - `test_submit_auto_job_without_model`: `submit --auto setup` submits with no added options; stdout says `no sizing
    model`.
  - `test_free_needs_auto`: `submit --free 32 synthetic` exits 2 and calls no sbatch.
- [ ] **Implement:** `--auto`/`--free` parsed in `parse_submit` and kept out of `opts`; `plan` runs before
      `need_connection`; `usage` prints the header up to its first bare `#` line, so `plan`, `--auto`, `--free`,
      `calibrate` and `SHERLOCK_SIZING` go in that block; `--auto` runs the protocol after parsing and before `cmd_submit`, appends `OPT` lines to
      `opts` and `ARG` lines to `args`, echoes `SAY` lines, and puts `META` into the meta json as `"sizing"`; a
      protocol exit 2 exits 2 before anything is pushed. Document `plan`, `--auto`, `--free`, `calibrate`,
      `SHERLOCK_SIZING` and `SHERLOCK_PYTHON` in the usage header.
- [ ] `scripts/eval tests/test_sherlock_script.py` passes; `scripts/eval` passes.

### Task 3: `calibrate`

**Files:** Modify `scripts/job_sizing.py` (add `calibrate`), `scripts/sherlock` (add `calibrate`). Tests:
`tests/test_job_sizing.py` (`test_calibrate_*`), `tests/test_sherlock_script.py` (`test_calibrate_*`).

**Interfaces (produces):**
- `calibrate(model: dict, bundle: str, today: str) -> tuple[dict, list[str]]`: the new model and report lines.
- CLI `job_sizing.py calibrate [--model PATH] [--today YYYY-MM-DD]`: bundle on stdin; rewrites the model file
  (`json.dumps(indent=2)` + newline) only if a value changed; prints the report, then a last line
  `updated <path>: review and commit it` or `unchanged <path>`. Entries that cannot be fitted stay exactly as they were.
- Bundle (from `scripts/sherlock calibrate`): per run dir `RUN <run_id>` and `META <meta.json on one line>`; then
  `SACCT <JobID>|<State>|<ElapsedRaw>|<AllocCPUS>` lines from one `sacct -X -P -n -o
  JobID,State,ElapsedRaw,AllocCPUS -j <ids>` call.

Rules: a row belongs to the run whose `job_id` is its JobID or the prefix before `_`; only `COMPLETED` rows; only
runs whose job has a model; shape from the meta `args`; workers = the `--jobs` value in meta `args` if present, else
AllocCPUS; per vocab, fit `T = fixed_s + spg x U / s(w)` by weighted least squares (weights 1/T^2) over its rows,
needing at least 2 distinct `U / s(w)` values (else the entry is kept, or not created, and the report says why); `fixed_s < 0` gives `fixed_s = 0` and `spg` refitted through the origin; store
`fixed_s` to 0.1 s, `seconds_per_generation` to 0.0001 s, `runs` = rows used, `calibrated` = today. Report: one line
per run with a `sizing` estimate (run id, estimate s, actual s, ratio), then old and new values per vocab.

- [ ] **Evals (Task 0 wrote them):**
  - `test_calibrate_recovers_parameters`: rows generated from `fixed_s` 30, spg 3.5 over S30/S500/200x3 shapes at
    1, 2, 8 and 16 cores (one array run with 4 tasks) recover 30 (abs 0.05) and 3.5 (abs 1e-3).
  - `test_calibrate_matches_weighted_least_squares`: three non-collinear rows give numpy's lstsq on rows scaled by 1/T.
  - `test_calibrate_ignores_unfinished_and_other_jobs`: adding FAILED, CANCELLED, TIMEOUT, RUNNING, PENDING rows
    (wild times) and a `wrds_pull` run leaves the result unchanged.
  - `test_calibrate_clamps_negative_fixed_cost`: rows implying S < 0 give `fixed_s == 0` and the through-origin spg.
  - `test_calibrate_keeps_vocab_with_too_few_runs`: one `restricted` run: no `restricted` entry, report mentions it.
  - `test_calibrate_uses_explicit_jobs_for_workers`: meta args `--jobs 15` with AllocCPUS 16 uses s(15).
  - `test_calibrate_reports_estimate_against_actual`: a run with `sizing.estimate_s` 1000 and ElapsedRaw 1200 has a
    report line with its run id, `1000` and `1200`.
  - `test_calibrate_cli_writes_model_only_on_change` (job_sizing CLI on a temp model file).
  - `test_calibrate_collects_meta_and_sacct` (sherlock, local mode, a fake `sacct` that prints prepared rows and logs
    its argv): two runs in `work/runs` update the `SHERLOCK_SIZING` file; the one sacct call has `-X`, `-P` and
    `-j` with both job ids.
- [ ] **Implement** to the rules above; `scripts/sherlock calibrate` needs the connection, sends no data to Sherlock,
      and prints the report followed by `jobs/sizing.json updated: review and commit it` when it changed.
- [ ] `scripts/eval tests/test_job_sizing.py tests/test_sherlock_script.py` passes; `scripts/eval` passes.

### Task 4 (main agent): review, docs, a real run

- [ ] Review the worktree: `/eval` there, `eval files changed` empty, `jobs/sizing.json` untouched, diff matches tasks.
- [ ] Docs: CLAUDE.md Commands (`plan`, `submit --auto`, `calibrate`), README "Running on Sherlock",
      `.claude/skills/sherlock/SKILL.md`, the spec's "Interface" pointing at this plan.
- [ ] On Sherlock: `scripts/sherlock submit --auto synthetic --vocab full --generations 30` (expect 2-4 cores);
      afterwards `scripts/sherlock calibrate` on the real history; record both in `decisions.md`; commit and push.
