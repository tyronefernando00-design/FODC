# <Pull request number>: <short title>

- **Contributor:** <name> (<affiliation, optional>)
- **Pull request:** #<number>
- **Kind of change:** speed / observer quality / new feature / certification
- **FODC version before:** <commit or version>   **after:** <commit>
- **Machine:** <OS, processor> (before and after on the same machine)

## What changed

<Two or three sentences.>

## Evidence

Standard benchmark sample (`benchmarks/default_sample`, 42 systems, default settings):

| Measure | Before | After |
| --- | --- | --- |
| Cases certified (q_min unchanged) | 42 / 42 | 42 / 42 |
| Independent audit passed | 42 / 42 | 42 / 42 |
| Coefficient target met | | |
| Median time (s) | | |
| Slowest time (s) | | |
| Largest max\|N, J, H, E\| | | |

<Add rows or a per-case table as the claim requires. For changes aimed at particular kinds
of system, add results from the structured benchmark classes concerned.>

## Mathematical justification

<Required only for changes to the decision procedure, the certificates or the exact
arithmetic: why every verdict remains a proof.>

## Raw results

<Folder `docs/evidence/<number>-<short-name>/` with the summaries, or "none".>
