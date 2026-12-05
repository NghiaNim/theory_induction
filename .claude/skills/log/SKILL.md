---
name: log
description: Update the work log (docs/log/) and push it, by dispatching the scribe agent in the background. Use after a batch of work (accepted subagent work, a run read, a decision), when the scribe-check Stop hook asks, or when the user types /log.
argument-hint: "[notes for the scribe: run IDs, job IDs, numbers, decisions]"
---

# /log

Dispatch the `scribe` agent (`.claude/agents/scribe.md`) with the Agent tool: `subagent_type: "scribe"`,
`run_in_background: true`. Don't write the log yourself and don't wait for it; keep working.

The brief is the only session context the scribe gets. Include:

- What was done since the last log entry and why (the request behind it).
- Facts git can't show: run IDs, Sherlock job IDs, wall times, R² and other numbers with where they came from,
  decisions (and whether they're in `docs/replication/decisions.md`), what's still open.
- `$ARGUMENTS`, if the user gave notes.

Leave out secrets, IPs, emails, hostnames and WRDS rows; the log is public.

When the scribe reports, relay one line to the user (entries written, commit, push result). If the push failed,
say why.
