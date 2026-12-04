# Eval loop: one eval command, main agent writes evals, subagents pass them

Approved 2026-12-02 (short design; small change).

## Intent

Make the repo's "build the eval before the experiment" rule into a working loop for Claude:

- The **main agent** writes evals and orchestrates. It does not write pipeline code.
- **Subagents** (as many as needed) each make a named set of evals pass.
- Both run evals through one short command, so nobody retypes long pytest invocations.
- Standing rule: a long command that gets run twice becomes a script plus a slash command, documented in CLAUDE.md.

Why now: the previous session reran the ~40-minute slow suite three times (`results/slow-final.log`,
`slow-rerun.log`, `slow-rerun2.log`) and the failure lines in those logs were truncated (`AssertionE...`), so the
reason for failure could not be read without rerunning.

## Goals

- `scripts/eval` with three modes: no args = fast suite; `slow` = slow suite; anything else = pytest selectors.
- Full output to `results/evals/<timestamp>-<label>.log` and `results/evals/latest.log`; the terminal gets only a
  summary with untruncated failure lines, counts, duration, log path.
- Summary flags eval files (`tests/`, `evals/`) changed vs HEAD.
- `/eval` project skill that wraps the script and says: read the log on failure, never rerun to see output; run
  `slow` in the background.
- Project permission so subagents can run `scripts/eval` without prompts.
- CLAUDE.md: Commands point at `scripts/eval` / `/eval`; new Eval loop section (roles, subagent brief, acceptance
  check, parallelism); new long-command rule; "How to extend" folded into the loop.

## Non-goals

- No hook that blocks subagent edits to `tests/`/`evals/` (option b, declined). Integrity relies on the rule plus the
  "eval files changed" line.
- No new scoreboard runner for `paper_targets.yaml`; targets are still checked inside tests.

## Approaches

- **(a, chosen) Rule + check.** Subagents never edit `tests/` or `evals/`; main agent commits evals before
  dispatch, so any eval-file change seen afterwards came from a subagent; `scripts/eval` prints those changes.
  Cheap; relies on discipline.
- **(b) Also a PreToolUse hook blocking subagent edits.** Enforced, but needs confirming that hooks can tell
  subagent calls apart, and blocks legitimate fixture work. Declined.
- Skill-only `/eval` with no script: rejected, because subagents and humans need the same short command, and
  the logic (log naming, summary extraction, integrity line) belongs in code, not prose.

## Builder's calls

- Script is bash (`scripts/eval`, executable, bash 3.2-compatible), calling `uv run pytest -vv`: pytest only
  leaves short-summary messages untruncated at verbosity >= 2.
- Every mode keeps `-W error::RuntimeWarning`.
- pytest exit code is propagated; "no tests collected" (exit 5) is reported as an error, not a pass.
- `results/` is already git-ignored, so logs never reach the public repo.

## Revisions after final review (2026-12-02)

- The integrity line compares against a pinned eval base (`scripts/eval pin` → `refs/eval/base`), falling back to
  HEAD; a subagent commit no longer hides eval edits. Subagents are also told not to commit.
- Eval files = `tests/`, `evals/`, `synth.py`, `paper_theories.py`, `targets.py` (`eval_paths` in the script).
- The summary reads FAILED/ERROR lines only from pytest's short summary, and prints an `ERROR:` line for exit 2
  (interrupted), 3 (internal error), 4 (usage) and 5 (nothing collected).
- The loop is global (`~/.claude/CLAUDE.md`, `~/.claude/skills/eval`), and `worktree.baseRef: head` makes subagent
  worktrees include locally committed evals.
