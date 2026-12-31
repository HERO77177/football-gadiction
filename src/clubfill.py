# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Fills the club gap from Football-Data.co.uk.

The aggregate (xgabora/Club-Football-Match-Data) has not been pushed since early
September 2026, so its copy of the current season stops there. Football-Data.co.uk
is the same upstream it was built from and updates every week, so this appends the
matches the aggregate is missing, in the same columns, and leaves everything else
alone.

Team names, division codes and the shots-on-target columns line up exactly with the
aggregate, so a club keeps one identity and one rating. ClubElo columns are not in
these files, so HomeElo and AwayElo are left empty; the model already treats a
missing ClubElo value as a flag rather than a hole.

Usage: clubfill.py [CACHE_DIR]   (default: ../cache, the folder refresh.sh uses)
"""
import csv, os, sys, urllib.request
"""Fills the club gap from Football-Data.co.uk.

The aggregate (xgabora/Club-Football-Match-Data) has not been pushed since early
September 2026, so its copy of the current season stops there. Football-Data.co.uk
is the same upstream it was built from and updates every week, so this appends the
matches the aggregate is missing, in the same columns, and leaves everything else
alone.

Team names, division codes and the shots-on-target columns line up exactly with the
aggregate, so a club keeps one identity and one rating. ClubElo columns are not in
these files, so HomeElo and AwayElo are left empty; the model already treats a
missing ClubElo value as a flag rather than a hole.

Usage: clubfill.py [CACHE_DIR]   (default: ../cache, the folder refresh.sh uses)

Set XG=1 to feed real expected goals into the target columns where the source has
them (the 2026/27 files carry HxG/AxG; earlier seasons do not). The rating stream
is calibrated on shots on target, so the xG figures are multiplied by the ratio of
the two scales measured on the overlap, which keeps one match moving a rating by
about the same amount whichever column it came from. Without XG=1 nothing changes.
"""
import csv, os, sys, urllib.request
from datetime import date

DIVISIONS = ['E0', 'E1', 'E2', 'E3', 'EC', 'SC0', 'SC1', 'SC2', 'SC3',
             'D1', 'D2', 'I1', 'I2', 'SP1', 'SP2', 'F1', 'F2',
             'N1', 'B1', 'P1', 'T1', 'G1']
URL = 'https://football-data.co.uk/mmz4281/%s/%s.csv'
COLUMNS = ['Division', 'MatchDate', 'HomeTeam', 'AwayTeam', 'FTHome', 'FTAway',
           'HomeTarget', 'AwayTarget', 'HomeElo', 'AwayElo']


def season_code(day):
    """Football-Data.co.uk names a season by its two years: 2627 for 2026/27."""
    year, month = day.year, day.month
    first = year if month >= 7 else year - 1
    return '%02d%02d' % (first % 100, (first + 1) % 100)


def num(text):
    """A source cell as a float, or None when it is empty or not a number."""
    try:
        value = float((text or '').strip())
        return value if value == value else None
    except (TypeError, ValueError):
        return None


def iso(text):
    """dd/mm/yy or dd/mm/yyyy, as the files use, to yyyy-mm-dd."""
    bits = (text or '').strip().split('/')
    if len(bits) != 3:
        return None
    d, m, y = bits
    y = int(y)
    y = y + 2000 if y < 100 else y
    try:
        return date(y, int(m), int(d)).isoformat()
    except ValueError:
        return None


def fetch(season, division):
    url = URL % (season, division)
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 football-gadiction'})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode('utf-8-sig', 'replace')


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'cache')
    path = os.path.join(cache, 'Matches.csv')
    if not os.path.exists(path):
        print('No Matches.csv in %s yet. Run refresh.sh first.' % cache)
        return 1
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or COLUMNS
        rows = list(reader)
    cutoff = max((r.get('MatchDate') or '')[:10] for r in rows)
    print('The aggregate ends at %s. Looking for club matches after that.' % cutoff)
    seasons = sorted({season_code(date.fromisoformat(cutoff)), season_code(date.today())})
    added, seen = [], set()
    for season in seasons:
        for division in DIVISIONS:
            try:
                text = fetch(season, division)
            except Exception as error:
                print('  %s %s: not read (%s)' % (season, division, error))
                continue
            fresh = 0
            for row in csv.DictReader(text.splitlines()):
                day = iso(row.get('Date'))
                if not day or day <= cutoff or row.get('FTHG') in (None, '') or row.get('FTAG') in (None, ''):
                    continue
                key = (division, day, row.get('HomeTeam'), row.get('AwayTeam'))
                if key in seen:
                    continue
                seen.add(key)
                fresh += 1
                added.append({
                    'Division': division, 'MatchDate': day,
                    'HomeTeam': row.get('HomeTeam'), 'AwayTeam': row.get('AwayTeam'),
                    'FTHome': row.get('FTHG'), 'FTAway': row.get('FTAG'),
                    'HomeTarget': row.get('HST'), 'AwayTarget': row.get('AST'),
                    'HomeElo': '', 'AwayElo': '',
                    '_hst': row.get('HST'), '_ast': row.get('AST'),
                    '_hxg': row.get('HxG'), '_axg': row.get('AxG'),
                })
            if fresh:
                print('  %s %s: %d matches' % (season, division, fresh))
    if not added:
        print('Nothing newer than the aggregate. Nothing appended.')
        return 0
    added.sort(key=lambda r: (r['MatchDate'], r['Division']))
    if os.environ.get('XG') == '1':
        both = [r for r in added if num(r['_hst']) is not None and num(r['_hxg']) is not None
                and num(r['_ast']) is not None and num(r['_axg']) is not None]
        if both:
            scale = sum(num(r['_hst']) + num(r['_ast']) for r in both) / sum(num(r['_hxg']) + num(r['_axg']) for r in both)
            used = 0
            for r in added:
                if num(r['_hxg']) is not None and num(r['_axg']) is not None:
                    r['HomeTarget'] = round(num(r['_hxg']) * scale, 3)
                    r['AwayTarget'] = round(num(r['_axg']) * scale, 3)
                    used += 1
            print('Real xG on %d of %d appended matches, scaled by %.3f to the shots-on-target units the ratings use.'
                  % (used, len(added), scale))
        else:
            print('XG=1 but the source carries no xG for these matches; keeping shots on target.')
    for r in added:
        for k in ('_hst', '_ast', '_hxg', '_axg'):
            r.pop(k, None)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        for row in added:
            writer.writerow(row)
    print('Appended %d matches from Football-Data.co.uk. The file now ends at %s.'
          % (len(added), added[-1]['MatchDate']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
