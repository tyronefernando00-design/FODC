# Evidence for accepted changes

Every accepted change to speed, observer quality or certification has its evidence here,
so the justification travels with the code: in every copy of the repository, every
release and every Zenodo archive.

One file per pull request: `docs/evidence/<pull-request-number>-<short-name>.md`, for example
`docs/evidence/0042-faster-pole-search.md`, written from [`TEMPLATE.md`](TEMPLATE.md). Raw
results (CSV or JSON summaries, not large work folders) can go in a folder of the same
name, for example `docs/evidence/0042-faster-pole-search/`.

Bug fixes whose evidence is a test added to the test suite or to
`solver_src/regression/` do not need a file here; the test is the evidence.

The changelog entry for each change links to its evidence file.
