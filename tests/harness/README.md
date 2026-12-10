# Harness tests

The research harness's own tests, copied with `src/lawful_mcp/harness_local` at the commit in
`src/lawful_mcp/HARNESS_UPSTREAM`. They run on the bundled sample (`../conftest.py`).

The research tests are written for the research repository's sample, which was drawn from an earlier
state of the corpus than the bundled one. Rewrites applied to every file when copying:

- `harness_local` becomes `lawful_mcp.harness_local`.
- The research sample's path (`data/sample.db`) becomes `data/fixture.db`.
- Documents the two samples hold under different ids: 형법 `statute_id=578` becomes `34292` (in force
  from 2026-10-02, where the research sample's is from 2026-03-12), 근로기준법 `statute_id=675` becomes
  `11189`, and the administrative rule `admrul-22349` becomes `admrul-22408`.

Assertions that depend on what only one of the samples holds are adapted by hand and marked
`lawful-mcp:` where they stand:

- This sample ships its laws' addenda and real tax treaties (`test_statute_fixes.py`,
  `test_statute_read_fixes.py`; `test_treaties.py` empties the treaty tables of its working copy before
  adding its own rows). Its annexed-table index has no raw-number column, and no law in it has an
  amendment after its current whole text, so `test_statute_read_fixes.py` adds one to its working copy.
- This sample carries the corrected sentencing tables, with the guideline notes (`sg_notes`) the
  research tests build for themselves: the 성범죄 injury sections have no factor rows
  (`test_harness.py`, `test_statistics_fixes.py`), 건조물침입 is under a guideline, 간통 has its
  article, 공동강요 takes one source crime, and 교특(치상) has judgments (`test_sentencing_fixes.py`).

The research `conftest.py` is not copied: `tests/conftest.py` does its setup, and `conftest.py` here
keeps its one fixture, the run date. The sample is built for that date
(`scripts/build_sample_db.py --as-of`).
