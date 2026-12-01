"""Collect FODC usage statistics from GitHub and update STATS.md.

GitHub keeps traffic data for 14 days only, so this is run weekly; each run merges the
latest 14 days into data/*.csv (one row per day, newest values kept) and appends a dated
snapshot of referrers, popular pages and release downloads. Then it rewrites STATS.md.

Usage:  python3 collect_stats.py [owner/repo]       (needs the GitHub CLI 'gh', signed in)
"""
import csv, datetime as dt, json, os, subprocess, sys

REPO = sys.argv[1] if len(sys.argv) > 1 else 'tyronefernando00-design/FODC'
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
TODAY = dt.date.today().isoformat()
START = '2026-12-07'          # public release of FODC V1.0; earlier days are not counted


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
views = merge_daily('views_daily.csv', gh('traffic/views').get('views', []))
clones = merge_daily('clones_daily.csv', gh('traffic/clones').get('clones', []))
refs = append_snapshot('referrers.csv',
                       [{'snapshot': TODAY, 'referrer': r['referrer'], 'count': r['count'],
                         'uniques': r['uniques']} for r in gh('traffic/popular/referrers')],
                       ['snapshot', 'referrer', 'count', 'uniques'])
paths = append_snapshot('popular_pages.csv',
                        [{'snapshot': TODAY, 'path': p['path'], 'count': p['count'],
                          'uniques': p['uniques']} for p in gh('traffic/popular/paths')],
                        ['snapshot', 'path', 'count', 'uniques'])
dl_now = []
for rel in gh('releases'):
    if rel.get('draft'):
        continue
    for a in rel.get('assets', []):
        dl_now.append({'snapshot': TODAY, 'release': rel['tag_name'], 'asset': a['name'],
                       'downloads': a['download_count']})
downloads = append_snapshot('release_downloads.csv', dl_now,
                            ['snapshot', 'release', 'asset', 'downloads'])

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
total_dl = sum(v[1] for v in latest.values())
tot_views = sum(int(r['count']) for r in views)
tot_clones = sum(int(r['count']) for r in clones)
first = START
last_refs = [r for r in refs if r['snapshot'] == TODAY]
last_paths = [p for p in paths if p['snapshot'] == TODAY][:10]

L = []
L.append('# FODC usage statistics\n')
L.append(f'Updated weekly from GitHub. Last update: **{TODAY}**. Data since {first}.\n')
L.append('| Since ' + first + ' | |\n|---|---|')
L.append(f'| Page views | {tot_views} |')
L.append(f'| Repository clones (includes each Google Colab session) | {tot_clones} |')
L.append(f'| Release downloads | {total_dl} |\n')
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
L.append('## Release downloads (total to date)\n')
if latest:
    L.append('| Release | File | Downloads |\n|---|---|---|')
    for (rel, asset), (_, n) in sorted(latest.items()):
        L.append(f'| {rel} | {asset} | {n} |')
else:
    L.append('No published release yet.')
L.append('')
L.append('## Where visitors came from (last 14 days)\n')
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
         'counts. Colab does not report usage; each Colab session downloads FODC from GitHub, '
         'so it appears among the clones (as do FODC\'s own automatic builds on GitHub). '
         'Full data: [`data/`](data/).')
open(os.path.join(HERE, 'STATS.md'), 'w').write('\n'.join(L) + '\n')
print(f'STATS.md updated: {tot_views} views, {tot_clones} clones, {total_dl} downloads since {first}.')
