#!/usr/bin/env python3
"""A one-screen digest of a run directory (observability section of
docs/superpowers/specs/2026-12-05-real-data-pipeline-design.md); `scripts/sherlock peek [RUN]` runs it on Sherlock.

Shows the job and its arguments (meta.json); the last log lines (module-system noise dropped); for induction output,
one line per round (the selected theory, "nothing selected", or the search's best while its projection is pending)
and the finished rounds' LLM spend; the headline numbers of known.json, mhat_report.json, gate_report.json and
scores.json; counts by source and label of the labels JSONL. Outputs are looked for in the directory named by the
job's --out argument (or beside it, for a file), in out/ and in the run directory itself.

Runs on Sherlock's host Python 3.6: standard library only. A running job may not have written a file yet, or may be
writing it: whatever cannot be read is skipped.

    python3 scripts/peek.py RUN_DIR
"""
import json
import os
import re
import shlex
import sys

LOG_LINES = 8  # of the newest log
OTHER_LOGS = 8  # older logs of an array shown by their last line
TAIL_BYTES = 65536  # read from the end of a log
DESC_WIDTH, EXPR_WIDTH, LOG_WIDTH = 100, 80, 160  # characters kept of a long description, expression, log line
TOP_SCORES = 6  # theories of scores.json shown
# Lmod's notice on every job's first lines: "The following modules were not unloaded: (Use "module --force purge"
# ...) 1) devel   2) math".
NOISE = re.compile(r"modules were not unloaded|module --force purge|^\s*(\d+\)\s*\S+\s*)+$")
ROUND_FILE = re.compile(r"^(round|search)_(\d+)\.json$")


def cut(text, width):
    return text if len(text) <= width else text[:width - 3] + "..."


def short(text, width):
    """One line of at most `width` characters (whitespace runs collapsed)."""
    return cut(" ".join(str(text).split()), width)


def num(v):
    """A number for display: 4 decimals for floats, n/a for missing or non-finite values."""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "%.4f" % v if v == v and abs(v) != float("inf") else "n/a"
    return "n/a" if v is None else str(v)


def load_json(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def arg_value(args, name):
    """The value of the last `name VALUE` or `name=VALUE` in a job's arguments (argparse: the last one wins)."""
    value = None
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            value = args[i + 1]
        elif a.startswith(name + "="):
            value = a[len(name) + 1:]
    return value


def resolve(run_dir, path):
    """Relative paths in a job's arguments resolve in the run dir (the jobs cd there)."""
    return path if os.path.isabs(path) else os.path.join(run_dir, path)


def shown(run_dir, path):
    rel = os.path.relpath(path, run_dir)
    return path if rel.startswith("..") else rel


# ------------------------------------------------------------- sections


def meta_lines(run_dir, meta):
    name = os.path.basename(os.path.normpath(run_dir))
    if not isinstance(meta, dict):
        return ["run %s (no meta.json)" % name]
    head = "run %s: job %s" % (meta.get("run_id") or name, meta.get("job") or "?")
    if meta.get("job_id"):
        head += ", Slurm job %s" % meta["job_id"]
    if meta.get("submitted"):
        head += ", submitted %s" % meta["submitted"]
    if meta.get("commit"):
        head += ", commit %s%s" % (str(meta["commit"])[:8], " (dirty)" if meta.get("dirty") else "")
    out = [head]
    args = [str(a) for a in meta.get("args") or []]
    out.append("  args: " + (" ".join(shlex.quote(a) for a in args) if args else "(none)"))
    opts = [str(a) for a in meta.get("sbatch_opts") or []]
    if opts:
        out.append("  sbatch: " + " ".join(shlex.quote(a) for a in opts))
    return out


def tail(path, n):
    """The last `n` lines of a log that are not blank or module-system noise."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - TAIL_BYTES))
            data = f.read()
    except OSError:
        return []
    lines = data.decode("utf-8", "replace").splitlines()
    if size > TAIL_BYTES:
        lines = lines[1:]  # the first may be cut
    kept = [l.rstrip() for l in lines if l.strip() and not NOISE.search(l)]
    return kept[-n:]


def mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def natural(path):
    """Sort key: array task 9 before task 10."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(path))]


def log_lines(run_dir):
    try:
        logs = sorted((os.path.join(run_dir, f) for f in os.listdir(run_dir) if f.endswith(".out")), key=natural)
    except OSError:
        logs = []
    logs = [p for p in logs if os.path.isfile(p)]
    if not logs:
        return ["log: no *.out yet (the job has not started)"]
    newest = max(logs, key=mtime)
    lines = tail(newest, LOG_LINES)
    out = ["log %s%s:" % (os.path.basename(newest), " (newest of %d)" % len(logs) if len(logs) > 1 else "")]
    out += ["  " + cut(l, LOG_WIDTH) for l in lines] or ["  (nothing yet)"]
    others = [p for p in logs if p != newest]
    if others:
        out.append("other logs, last line:")
        for p in others[:OTHER_LOGS]:
            last = tail(p, 1)
            out.append("  %s: %s" % (os.path.basename(p), cut(last[0], LOG_WIDTH - 40) if last else "(nothing yet)"))
        if len(others) > OTHER_LOGS:
            out.append("  ... and %d more" % (len(others) - OTHER_LOGS))
    return out


def induction_lines(run_dir, d):
    files = {"round": {}, "search": {}}
    try:
        names = os.listdir(d)
    except OSError:
        names = []
    for name in names:
        m = ROUND_FILE.match(name)
        if m:
            files[m.group(1)][int(m.group(2))] = os.path.join(d, name)
    rounds = sorted(set(files["round"]) | set(files["search"]))
    if not rounds:
        return []
    out = ["induction %s:" % shown(run_dir, d)]
    spent, calls, finished = 0.0, 0, 0
    for r in rounds:
        rec = load_json(files["round"][r]) if r in files["round"] else None
        if isinstance(rec, dict):
            line = round_line(r, rec)
            llm = rec.get("llm")
            if isinstance(llm, dict) and isinstance(llm.get("spent_usd"), (int, float)):
                spent += llm["spent_usd"]
                calls += int(llm.get("calls") or 0)
                finished += 1
        elif r in files["search"]:
            line = search_line(r, load_json(files["search"][r]))
        else:
            line = None
        if line:
            out.append("  " + line)
    if finished:
        out.append("  LLM spend over %d finished round%s: $%.2f (%d calls)"
                   % (finished, "" if finished == 1 else "s", spent, calls))
    return out


def round_line(r, rec):
    sel = rec.get("selection")
    if not isinstance(sel, dict):
        best = rec.get("best") if isinstance(rec.get("best"), dict) else {}
        return "round %d: nothing selected (search best R2 %s)" % (r, num(best.get("r2_cv")))
    return "round %d: marginal R2 %s | %s | %s" % (r, num(sel.get("r2_marginal")),
                                                  short(sel.get("description", ""), DESC_WIDTH),
                                                  short(sel.get("expr_text", ""), EXPR_WIDTH))


def search_line(r, search):
    if not isinstance(search, dict) or not isinstance(search.get("best"), dict):
        return None
    best = search["best"]
    p = best.get("p_bind")
    return "round %d: projection pending; search best R2 %s, p_bind %s | %s" % (
        r, num(best.get("r2_cv")), "%.2f" % p if isinstance(p, float) else num(p),
        short(best.get("expr", ""), EXPR_WIDTH))


def numbers(d, keys):
    return ", ".join("%s %s" % (k, num(d[k])) for k in keys if k in d)


def verdicts(targets):
    """'2 pass, 1 FAIL (id)' from a {target id: {"pass": bool, ...}} block."""
    if not isinstance(targets, dict):
        return ""
    passed = [t for t, v in targets.items() if isinstance(v, dict) and v.get("pass") is True]
    failed = [t for t, v in targets.items() if isinstance(v, dict) and v.get("pass") is False]
    if not passed and not failed:
        return ""
    text = "targets: %d pass, %d FAIL" % (len(passed), len(failed))
    return text + (" (%s)" % ", ".join(failed) if failed else "")


def known_line(d):
    theories = ["%s %s" % (k, num(v.get("pooled_cv"))) for k, v in d.items()
                if isinstance(v, dict) and "pooled_cv" in v]
    ehat = ["%s %s" % (k, num(v)) for k, v in sorted(d.items()) if k.startswith("ehat_r2_")]
    out = ["  pooled CV R2: " + ", ".join(theories)] if theories else []
    if ehat or "rows" in d:
        out.append("  " + ", ".join(ehat + (["rows %s" % num(d["rows"])] if "rows" in d else [])))
    return out


def mhat_line(d):
    checks = d.get("checks") if isinstance(d.get("checks"), dict) else {}
    parts = []
    for k in ("K3_mhat", "K4_all_five_on_mhat", "S1_sticky_on_mhat", "rows"):
        if k in d:
            mark = {True: " (pass)", False: " (FAIL)"}.get(checks.get(k), "")
            parts.append("%s %s%s" % (k, num(d[k]), mark))
    return ["  " + ", ".join(parts)] if parts else []


def gate_line(d):
    rep = d.get("report") if isinstance(d.get("report"), dict) else d
    keys = ("heldout_auc", "heldout_accuracy", "train_auc", "positive_rate", "n_train", "n_heldout")
    out = ["  " + numbers(rep, keys)] if any(k in rep for k in keys) else []
    v = verdicts(d.get("targets"))
    if v or "n_examples" in d:
        out.append("  " + "; ".join(x for x in (numbers(d, ("n_examples",)), v) if x))
    return out


def scores_line(d):
    th = [t for t in d.get("theories") or [] if isinstance(t, dict) and isinstance(t.get("r2"), (int, float))]
    th.sort(key=lambda t: -t["r2"])
    out = []
    if th:
        top = ", ".join("%s %s" % (t.get("name"), num(t["r2"])) for t in th[:TOP_SCORES])
        more = " (+%d more)" % (len(th) - TOP_SCORES) if len(th) > TOP_SCORES else ""
        out.append("  fold-5 R2: " + top + more)
    v = verdicts(d.get("targets"))
    if v:
        out.append("  " + v)
    return out


REPORTS = [("known.json", known_line), ("mhat_report.json", mhat_line), ("gate_report.json", gate_line),
           ("scores.json", scores_line)]


def report_lines(run_dir, dirs):
    out = []
    for name, fmt in REPORTS:
        for d in dirs:
            path = os.path.join(d, name)
            data = load_json(path) if os.path.isfile(path) else None
            if isinstance(data, dict):
                lines = fmt(data)
                if lines:
                    out += ["%s:" % shown(run_dir, path)] + lines
                break
    return out


def labels_lines(run_dir, path):
    by_source, by_label, n = {}, {}, 0
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # blank, or the line being written
                if not isinstance(row, dict):
                    continue
                n += 1
                s, lab = str(row.get("source")), row.get("label")
                by_source[s] = by_source.get(s, 0) + 1
                by_label[lab] = by_label.get(lab, 0) + 1
    except OSError:
        return []
    sources = ", ".join("%s %d" % (s, c) for s, c in sorted(by_source.items()))
    labels = ", ".join("label %s: %d" % (lab, c) for lab, c in sorted(by_label.items(), key=lambda kv: str(kv[0])))
    return ["labels %s: %d examples" % (shown(run_dir, path), n)] + (["  %s; %s" % (sources, labels)] if n else [])


# ------------------------------------------------------------- main


def output_dirs(run_dir, out_arg):
    """Where a run's outputs may be: the --out dir (or the dir of an --out file), out/, the run dir."""
    dirs = []
    if out_arg:
        p = resolve(run_dir, out_arg)
        dirs.append(p if os.path.isdir(p) else os.path.dirname(p))
    dirs += [os.path.join(run_dir, "out"), run_dir]
    seen, unique = set(), []
    for d in dirs:
        key = os.path.normpath(d)
        if key not in seen and os.path.isdir(d):
            seen.add(key)
            unique.append(d)
    return unique


def labels_path(run_dir, out_arg):
    if out_arg and out_arg.endswith(".jsonl"):
        return resolve(run_dir, out_arg)
    default = os.path.join(run_dir, "out", "labels.jsonl")
    return default if os.path.isfile(default) else None


def digest(run_dir):
    meta = load_json(os.path.join(run_dir, "meta.json"))
    args = [str(a) for a in meta.get("args") or []] if isinstance(meta, dict) else []
    out_arg = arg_value(args, "--out")
    dirs = output_dirs(run_dir, out_arg)
    lines = meta_lines(run_dir, meta) + log_lines(run_dir)
    for d in dirs:
        found = induction_lines(run_dir, d)
        if found:
            lines += found
            break
    lines += report_lines(run_dir, dirs)
    labels = labels_path(run_dir, out_arg)
    if labels and os.path.isfile(labels):
        lines += labels_lines(run_dir, labels)
    return lines


def main(argv):
    if len(argv) != 1:
        sys.stderr.write("usage: python3 scripts/peek.py RUN_DIR\n")
        return 2
    run_dir = argv[0]
    if not os.path.isdir(run_dir):
        sys.stderr.write("peek: no run dir %s\n" % run_dir)
        return 1
    text = "\n".join(digest(run_dir)) + "\n"
    # UTF-8 whatever the locale (Python 3.6 under LANG=C would encode stdout as ASCII and fail on a description).
    sys.stdout.flush()
    sys.stdout.buffer.write(text.encode("utf-8", "replace"))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
