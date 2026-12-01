# FODC usage statistics (branch `stats`)

This branch holds FODC's usage statistics, kept separate from the code on `main`.
See **[STATS.md](STATS.md)**. It is updated weekly by `collect_stats.py`, which reads GitHub's
traffic data (kept by GitHub for 14 days only) and adds it to the tables in `data/`.
