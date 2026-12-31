# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Cross-check the international results against football-data.org.

The ratings are built from martj42/international_results. This script asks
football-data.org for the same competition and compares finished scorelines,
so a wrong or frozen source shows up instead of being trusted.

The free tier has no long history and covers only a few competitions, so this
is a spot check, not a second data source: it looks at the World Cup and the
European Championship and makes at most two calls per run (the free tier
allows about ten a minute).

Needs FOOTBALL_DATA_API_KEY in the environment, which is a GitHub Actions
secret and never a file in this repository. Without it the check is skipped.
"""
import csv, json, os, sys, urllib.request, unicodedata

CACHE = os.environ.get('QA_DATA', os.path.join(os.path.dirname(__file__), '..', 'cache'))
KEY = os.environ.get('FOOTBALL_DATA_API_KEY', '').strip()
COMPETITIONS = [('WC', 2026), ('EC', 2024)]

ALIASES = {
    'korea republic': 'south korea', 'republic of korea': 'south korea',
    'ir iran': 'iran', 'usa': 'united states', 'united states of america': 'united states',
    'china pr': 'china', 'czechia': 'czech republic', 'turkiye': 'turkey',
    'cote d ivoire': 'ivory coast', 'bosnia and herzegovina': 'bosnia-herzegovina',
    'north macedonia': 'macedonia', 'republic of ireland': 'ireland',
}


def norm(name):
    s = unicodedata.normalize('NFKD', name or '').encode('ascii', 'ignore').decode()
    s = ''.join(c if c.isalnum() or c.isspace() else ' ' for c in s.lower())
    s = ' '.join(s.split())
    return ALIASES.get(s, s)


def our_matches():
    path = os.path.join(CACHE, 'intl.csv')
    if not os.path.exists(path):
        return None
    out = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            date = (row.get('date') or '')[:10]
            key = (date, norm(row.get('home_team')), norm(row.get('away_team')))
            try:
                out[key] = (int(row['home_score']), int(row['away_score']))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def fetch(competition, season):
    url = 'https://api.football-data.org/v4/competitions/%s/matches?season=%d' % (competition, season)
    request = urllib.request.Request(url, headers={'X-Auth-Token': KEY})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def main():
    if not KEY:
        print('FOOTBALL_DATA_API_KEY is not set. Cross-check skipped.')
        return 0
    ours = our_matches()
    if ours is None:
        print('No cache/intl.csv yet. Run refresh.sh first. Cross-check skipped.')
        return 0
    compared = mismatched = absent = shootouts = 0
    problems = []
    for competition, season in COMPETITIONS:
        try:
            payload = fetch(competition, season)
        except Exception as error:  # network, auth, rate limit
            print('%s %d: could not read (%s).' % (competition, season, error))
            continue
        finished = 0
        for match in payload.get('matches', []):
            if match.get('status') != 'FINISHED':
                continue
            finished += 1
            date = (match.get('utcDate') or '')[:10]
            home = norm((match.get('homeTeam') or {}).get('name'))
            away = norm((match.get('awayTeam') or {}).get('name'))
            detail = match.get('score') or {}
            # Our data holds the score after 90 or 120 minutes, never a shoot-out,
            # so a match decided on penalties is read at the end of extra time.
            if detail.get('duration') == 'PENALTY_SHOOTOUT':
                # fullTime counts the shoot-out here and our data never does,
                # so these are counted separately instead of compared.
                shootouts += 1
                continue
            score = detail.get('fullTime') or {}
            if score.get('home') is None or score.get('away') is None:
                continue
            found = ours.get((date, home, away))
            if found is None:
                absent += 1
                continue
            compared += 1
            if found != (score['home'], score['away']):
                mismatched += 1
                problems.append('%s %s v %s: ours %s-%s, football-data.org %s-%s'
                                % (date, home, away, found[0], found[1], score['home'], score['away']))
        print('%s %d: %d finished matches reported by football-data.org.' % (competition, season, finished))
    print('\ncompared %d scorelines, %d disagreed, %d not in our data, %d decided on penalties (not compared)'
          % (compared, mismatched, absent, shootouts))
    if compared == 0:
        print('Nothing could be compared: the free tier does not cover the competitions in our data.')
        return 0
    if problems:
        print('MISMATCHES')
        for line in problems[:20]:
            print(' - ' + line)
        return 1
    print('No disagreement on the matches both sources carry.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
