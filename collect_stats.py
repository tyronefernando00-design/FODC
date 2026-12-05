"""Collect FODC usage statistics from GitHub and update STATS.md.

GitHub keeps traffic data for 14 days only, so this is run daily; each run merges the
latest 14 days into data/*.csv (one row per day, newest values kept) and appends a dated
snapshot of referrers, popular pages and release downloads. Then it rewrites STATS.md.

Usage:  python3 collect_stats.py [owner/repo] [--zenodo VIEWS DOWNLOADS] [--fex DOWNLOADS]
(needs the GitHub CLI 'gh', signed in). --zenodo and --fex record the counts shown on the
Zenodo record and the MATLAB File Exchange page (read by whoever runs this), with today's date.
"""
import csv, datetime as dt, json, os, subprocess, sys

args = sys.argv[1:]
external = {}
def _take(flag, n):
    if flag in args:
        i = args.index(flag); vals = args[i + 1:i + 1 + n]; del args[i:i + 1 + n]
        if len(vals) != n or not all(v.isdigit() for v in vals):
            raise SystemExit(f'{flag} needs {n} whole number(s)')
        return [int(v) for v in vals]
z = _take('--zenodo', 2)
f = _take('--fex', 1)
if z: external[('Zenodo', 'views')], external[('Zenodo', 'downloads')] = z
if f: external[('MATLAB File Exchange', 'downloads')] = f[0]
REPO = args[0] if args else 'tyronefernando00-design/FODC'
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
TODAY = dt.date.today().isoformat()
START = '2026-12-02'          # public release of FODC V1.0; earlier days are not counted


def gh(path):
    out = subprocess.run(['gh', 'api', f'repos/{REPO}/{path}'], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f'gh api {path} failed: {out.stderr.strip()}')
    return json.loads(out.stdout)


def read(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return []
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def write(name, rows, fields):
    with open(os.path.join(DATA, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def merge_daily(name, items):
    rows = {r['date']: r for r in read(name)}
    for it in items:
        d = it['timestamp'][:10]
        if d < START:
            continue
        rows[d] = {'date': d, 'count': it['count'], 'uniques': it['uniques']}
    rows = [rows[d] for d in sorted(rows)]
    write(name, rows, ['date', 'count', 'uniques'])
    return rows


def append_snapshot(name, new_rows, fields):
    rows = [r for r in read(name) if r['snapshot'] != TODAY] + new_rows
    write(name, rows, fields)
    return rows


os.makedirs(DATA, exist_ok=True)
tv, tc = gh('traffic/views'), gh('traffic/clones')
views = merge_daily('views_daily.csv', tv.get('views', []))
clones = merge_daily('clones_daily.csv', tc.get('clones', []))
# GitHub's own count of distinct visitors over the last 14 days (each person counted once,
# however many days they visited); kept per run so the history is not lost.
uniq14 = append_snapshot('unique_14days.csv',
                         [{'snapshot': TODAY, 'visitors': tv.get('uniques', 0),
                           'cloners': tc.get('uniques', 0)}],
                         ['snapshot', 'visitors', 'cloners'])
# The same 14-day count, keyed by the last day GitHub has published (it publishes days late).
# Comparing consecutive days gives the number of visitors seen for the first time that day.
last_day = max((it['timestamp'][:10] for it in tv.get('views', [])), default=None)
by_day = {r['through']: r for r in read('distinct_visitors_by_day.csv')}
if last_day:
    by_day[last_day] = {'through': last_day, 'distinct_14days': tv.get('uniques', 0)}
by_day = [by_day[d] for d in sorted(by_day)]
write('distinct_visitors_by_day.csv', by_day, ['through', 'distinct_14days'])
refs = append_snapshot('referrers.csv',
                       [{'snapshot': TODAY, 'referrer': r['referrer'], 'count': r['count'],
                         'uniques': r['uniques']} for r in gh('traffic/popular/referrers')],
                       ['snapshot', 'referrer', 'count', 'uniques'])
paths = append_snapshot('popular_pages.csv',
                        [{'snapshot': TODAY, 'path': p['path'], 'count': p['count'],
                          'uniques': p['uniques']} for p in gh('traffic/popular/paths')],
                        ['snapshot', 'path', 'count', 'uniques'])
dl_now = []
current = None          # the latest published (non-draft, non-prerelease) release
for rel in gh('releases'):
    if rel.get('draft'):
        continue
    if not rel.get('prerelease') and (current is None or rel['published_at'] > current[1]):
        current = (rel['tag_name'], rel['published_at'])
    for a in rel.get('assets', []):
        dl_now.append({'snapshot': TODAY, 'release': rel['tag_name'], 'asset': a['name'],
                       'downloads': a['download_count']})
downloads = append_snapshot('release_downloads.csv', dl_now,
                            ['snapshot', 'release', 'asset', 'downloads'])
ext_rows = read('external.csv')
if external:
    ext_rows = append_snapshot('external.csv',
                               [{'snapshot': TODAY, 'source': k[0], 'metric': k[1], 'value': v}
                                for k, v in external.items()],
                               ['snapshot', 'source', 'metric', 'value'])
ext_latest = {}
for r in ext_rows:
    ext_latest[(r['source'], r['metric'])] = (r['snapshot'], int(r['value']))

# ---------------------------------------------------------------- STATS.md
def iso_week(d):
    y, w, _ = dt.date.fromisoformat(d).isocalendar()
    return f'{y}-W{w:02d}'

weeks = {}
for r in views:
    k = iso_week(r['date']); weeks.setdefault(k, [0, 0, 0, 0])
    weeks[k][0] += int(r['count']); weeks[k][1] += int(r['uniques'])
for r in clones:
    k = iso_week(r['date']); weeks.setdefault(k, [0, 0, 0, 0])
    weeks[k][2] += int(r['count']); weeks[k][3] += int(r['uniques'])
wk = sorted(weeks)[-26:]

latest = {}
for r in downloads:
    latest[(r['release'], r['asset'])] = (r['snapshot'], int(r['downloads']))
COLAB_ASSET = 'colab_session.txt'   # tiny file the Colab notebook downloads once per session
# Package downloads: the platform zips. The .mltbx (MATLAB toolbox without the solver) is left out
# of the total: its users then download a zip through FODC_install, and File Exchange fetches it too.
total_dl = sum(v[1] for (rel, a), v in latest.items() if a != COLAB_ASSET and not a.endswith('.mltbx'))
colab_sessions = sum(v[1] for (rel, a), v in latest.items() if a == COLAB_ASSET)
# Badge data for the README (shields.io endpoint): package downloads only, not Colab sessions.
json.dump({'schemaVersion': 1, 'label': 'downloads', 'message': str(total_dl), 'color': 'blue'},
          open(os.path.join(HERE, 'badge_downloads.json'), 'w'))
json.dump({'schemaVersion': 1, 'label': 'Colab sessions', 'message': str(colab_sessions), 'color': 'orange'},
          open(os.path.join(HERE, 'badge_colab.json'), 'w'))
tot_views = sum(int(r['count']) for r in views)
tot_clones = sum(int(r['count']) for r in clones)
first = START
last_refs = [r for r in refs if r['snapshot'] == TODAY]
last_paths = [p for p in paths if p['snapshot'] == TODAY][:10]

L = []
L.append('# FODC usage statistics\n')
L.append(f'Updated daily from GitHub. Last update: **{TODAY}**. Data since {first}.\n')
L.append('| Since ' + first + ' | |\n|---|---|')
L.append(f'| Page views | {tot_views} |')
L.append(f"| Distinct visitors in the last 14 days (each counted once) | {uniq14[-1]['visitors']} |")
L.append(f'| Repository clones (includes Colab sessions and automatic builds) | {tot_clones} |')
L.append(f'| Release downloads (GitHub, packages) | {total_dl} |')
L.append(f'| Google Colab sessions (all versions) | {colab_sessions} |')
for (src, metric), (when, v) in sorted(ext_latest.items()):
    L.append(f'| {src} {metric} (to {when}) | {v} |')
L.append('')
if wk:
    L.append('## Weekly views and clones\n')
    L.append('```mermaid\nxychart-beta\n    title "Page views per week"')
    L.append('    x-axis [' + ', '.join(f'"{w[5:]}"' for w in wk) + ']')
    L.append('    y-axis "views"')
    L.append('    bar [' + ', '.join(str(weeks[w][0]) for w in wk) + ']\n```\n')
    L.append('| Week | Views | Unique visitors (sum of daily) | Clones | Unique cloners (sum of daily) |')
    L.append('|---|---|---|---|---|')
    for w in reversed(wk):
        v = weeks[w]
        L.append(f'| {w} | {v[0]} | {v[1]} | {v[2]} | {v[3]} |')
    L.append('')
# ---- day by day: new and returning visitors
d14 = {r['through']: int(r['distinct_14days']) for r in by_day}
vday = {r['date']: int(r['uniques']) for r in views}
def _day(d, k):
    return (dt.date.fromisoformat(d) + dt.timedelta(days=k)).isoformat()
def _uniques(d):            # visitors on day d; None if unknown (before the data starts)
    if d in vday:
        return vday[d]
    return 0 if d < '2026-12-01' else (1 if d == '2026-12-01' else None)   # 1 Dec: owner, pre-release
L.append('## Day by day (last 14 days)\n')
L.append('*New* visitors had not visited in the previous 13 days; *returning* visitors had. '
         'They come from the change in GitHub\'s 14-day count of distinct visitors, so they are '
         'shown only for days where that count is known for the day itself and the day before. '
         'When the day leaving the 14-day window had visitors, the split is uncertain and a range '
         'is shown. The maintainer\'s own visits are included.\n')
L.append('| Date | Views | Visitors | New | Returning |\n|---|---|---|---|---|')
for r in list(reversed(views))[:14]:
    d, n = r['date'], int(r['uniques'])
    new_s = ret_s = '–'
    prev = _day(d, -1)
    if d in d14 and prev in d14:
        delta = d14[d] - d14[prev]
        drop = _uniques(_day(d, -14))
        if drop is not None:
            lo, hi = max(0, delta), min(n, delta + drop)
            if lo <= hi:
                new_s = str(lo) if lo == hi else f'{lo}–{hi}'
                ret_s = str(n - lo) if lo == hi else f'{n - hi}–{n - lo}'
    L.append(f"| {d} | {r['count']} | {n} | {new_s} | {ret_s} |")
L.append('')
L.append('## Release downloads (total to date)\n')
if latest:
    L.append('| Release | File | Downloads |\n|---|---|---|')
    for (rel, asset), (_, n) in sorted(latest.items()):
        if asset != COLAB_ASSET:
            note = ' (MATLAB toolbox; not in the total)' if asset.endswith('.mltbx') else ''
            L.append(f'| {rel} | {asset}{note} | {n} |')
else:
    L.append('No published release yet.')
L.append('')
L.append('## Google Colab sessions by version\n')
colab_rows = {rel: n for (rel, a), (_, n) in latest.items() if a == COLAB_ASSET}
cur = current[0] if current else None
if cur in colab_rows:
    L.append(f'Current version, **{cur}**: **{colab_rows[cur]}** sessions.\n')
    earlier = sorted(r for r in colab_rows if r != cur)
    if earlier:
        L.append('| Earlier version | Sessions |\n|---|---|')
        for rel in earlier:
            L.append(f'| {rel} | {colab_rows[rel]} |')
        L.append(f'| **All versions** | **{colab_sessions}** |')
elif cur:
    L.append(f'The current version, {cur}, has no `colab_session.txt` attached, so its Colab '
             'sessions are not being counted. Attach the file to the release to resume counting.')
else:
    L.append('Counting starts when the first release with `colab_session.txt` is published.')
L.append('')
L.append('## Zenodo and MATLAB File Exchange (totals to date)\n')
if ext_latest:
    L.append('| Site | Views | Downloads | As of |\n|---|---|---|---|')
    for src in sorted({k[0] for k in ext_latest}):
        v = ext_latest.get((src, 'views')); d = ext_latest.get((src, 'downloads'))
        when = max(x[0] for x in (v, d) if x)
        L.append(f"| {src} | {v[1] if v else '–'} | {d[1] if d else '–'} | {when} |")
else:
    L.append('Not recorded yet.')
L.append('')
L.append('## Links from other sites (last 14 days)\n')
L.append('Visitors who arrived by clicking a link on another website. Visitors who type the address, use a bookmark or follow a link in an email are not listed here; all visitors are counted in the weekly table above.\n')
if last_refs:
    L.append('| Site | Views | Unique visitors |\n|---|---|---|')
    for r in last_refs:
        L.append(f"| {r['referrer']} | {r['count']} | {r['uniques']} |")
else:
    L.append('No referring sites recorded in the last 14 days.')
L.append('')
L.append('## Most viewed pages (last 14 days)\n')
if last_paths:
    L.append('| Page | Views | Unique visitors |\n|---|---|---|')
    for p in last_paths:
        L.append(f"| `{p['path']}` | {p['count']} | {p['uniques']} |")
else:
    L.append('No page views recorded in the last 14 days.')
L.append('')
L.append('Unique visitors are counted by GitHub per day, so weekly figures are sums of daily '
         'counts, and someone who visits on several days is counted on each day. The figure '
         '"distinct visitors in the last 14 days" is GitHub\'s own count in which each visitor is '
         'counted once. Colab sessions are counted by a small file, `colab_session.txt`, that the Colab '
         'notebook downloads from the latest release when its setup cell runs (no personal data). '
         'Each session also clones the repository, so it appears among the clones too, as do '
         'FODC\'s own automatic builds on GitHub. '
         'Full data: [`data/`](data/).')
open(os.path.join(HERE, 'STATS.md'), 'w').write('\n'.join(L) + '\n')
print(f'STATS.md updated: {tot_views} views, {tot_clones} clones, {total_dl} downloads, {colab_sessions} Colab sessions since {first}.')
