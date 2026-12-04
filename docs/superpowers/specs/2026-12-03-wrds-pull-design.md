# WRDS raw pull

Approved 2026-12-03 (short design; the user approved the outline and asked to run it as soon as it is ready).

## Intent

Pull the raw WRDS tables the replication needs, once, onto Sherlock, so every later stage (panel build, features,
Ê, m̂) works from local parquet. Access verified by job 54643776: all 12 tables readable with the user's
`~/.pgpass` on Sherlock. Raw means raw: all columns, no transformations; the panel build decides what to use.

## Decisions

- **Tables** (all columns, `SELECT *`), chunked by year of a date column so no query or file is large:

  | Table | Chunk on | Filter |
  |---|---|---|
  | `ibes.statsumu_epsus` | `statpers` | |
  | `ibes.actu_epsus` | `pends` | |
  | `ibes.actpsumu_epsus` | `statpers` | |
  | `wrdsapps_finratio.firm_ratio` | `public_date` | |
  | `crsp.msf` | `date` | |
  | `crsp.msf_v2` | `mthcaldt` | |
  | `comp.funda` | `datadate` | `indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C'` |
  | `comp.fundq` | `datadate` | same |
  | `wrdsapps_link_crsp_ibes.ibcrsphist`, `crsp.msenames`, `crsp.msedelist`, `crsp.ccmxpf_linktable` | whole table | |

  The Compustat filters are the standard ones (ZZL's `00_DataDownload` uses them, plus `curcd='USD'`, which we leave
  to the panel build). CRSP legacy and CIZ (`msf_v2`) both, since the legacy file may stop before our window ends.
- **Years** 1970–2025 by default: the panel is 1984–2024, fundamentals need up to 8 years of lags, and 2024
  forecasts need 2025 actuals. Each dated table also gets a `null` chunk (`<col> IS NULL`) so no row is dropped for
  a missing date. Rows dated before 1970 are not pulled.
- **Layout.** `<out>/<schema.table>/<YYYY|all|null>.parquet`, written atomically (temp file + rename), plus
  `<out>/manifest.jsonl`, one line per chunk (table, chunk, rows, columns, seconds, SQL). A chunk whose file exists
  is skipped, so a rerun resumes. A failed chunk leaves no file, is reported, and the run continues; exit 1 if any
  chunk failed. Object columns pyarrow can't type are written as strings (recorded in the manifest).
- **Where.** The job pulls into `$WORK/raw` (scratch: the I/O stays off NFS), then copies to
  `$PROJECT/data/raw` (group home: snapshotted, not purged), group-readable. Readers: the `tdesilva` group, which is
  as wide as the group directory allows; WRDS data is not opened to all Sherlock users (licence).
- **Credentials.** Only `~/.pgpass` on Sherlock (user-created); no password option, nothing printed. One connection
  per run, so at most one Duo push.
- **Env.** `scripts/wrds_pull.py` is standalone (no `theory_induction` import), run in the project image with a
  throwaway env: `uv run --no-project --with wrds==3.5.0 --with pyarrow` (`wrds` pins pandas < 2.3).
- **Job.** `jobs/wrds_pull.sbatch`, `-p tdesilva,normal -t 24:00:00 -c 2 --mem 16G`, mail END,FAIL. Script args
  pass through (`--tables`, `--years`), so a small first pull can test the path.

## Evals

`tests/test_wrds_pull.py` (fake connection, no network): plan covers the 12 tables with year, `null` and `all`
chunks; SQL has the year bounds and the Compustat filters; parquet + manifest written and read back; reruns skip
done chunks; a failing chunk leaves no file and sets the exit code; mixed-type columns still write; `--dry-run`
never connects; no password option. Acceptance on the cluster: a one-table pull, then the full pull; per-table row
counts by year in the manifest, checked for gaps.

## Approaches

Raw `SELECT *` by year chunk (chosen): simple, complete, resumable. Curating columns at pull time (ZZL style) was
rejected: it bakes panel decisions into the pull and forces re-pulls when a feature needs another column.
