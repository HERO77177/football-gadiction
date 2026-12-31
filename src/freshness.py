# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
"""Freshness guard: refuses to republish data that has not moved.

Compares three dates for each dataset:
  source  the newest match in the file refresh.sh just downloaded
  built   the newest match the rebuild actually used (app/data_*.json "end")
  commit  the newest match already in the repository

Exit 0 only when the rebuild advanced. Exit 1 when the source has newer
matches than the rebuild (the pipeline is lagging), or when nothing advanced
at all (the source itself has stopped). The workflow turns a non-zero exit
into a failing job and an issue, so the site can never quietly keep serving
old numbers.
"""
import json, os, subprocess, sys

CACHE = os.environ.get('QA_DATA', os.path.join(os.path.dirname(__file__), '..', 'cache'))
DATA = os.path.join(os.path.dirname(__file__), '..', 'app')
SETS = {'intl': ('intl.csv', 'date'), 'club': ('Matches.csv', 'MatchDate')}


def newest_in_csv(path, column):
    import csv
    newest = None
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            d = (row.get(column) or '').strip()
            if len(d) >= 10 and (newest is None or d[:10] > newest):
                newest = d[:10]
    return newest


def built_date(name):
    with open(os.path.join(DATA, 'data_%s.json' % name), encoding='utf-8') as f:
        return json.load(f).get('end')


def committed_date(name):
    try:
        blob = subprocess.run(['git', 'show', 'HEAD:app/data_%s.json' % name],
                              capture_output=True, text=True, check=True).stdout
        return json.loads(blob).get('end')
    except (subprocess.CalledProcessError, ValueError):
        return None


def main():
    problems, rows = [], []
    for name, (filename, column) in SETS.items():
        built = built_date(name)
        committed = committed_date(name)
        source_path = os.path.join(CACHE, filename)
        source = newest_in_csv(source_path, column) if os.path.exists(source_path) else None
        rows.append((name, source, built, committed))
        if source and built and source > built:
            problems.append('%s: the source has matches to %s but the rebuild only used %s' % (name, source, built))
        elif committed and built and built <= committed:
            if source and source > committed:
                problems.append('%s: the source has matches to %s but the rebuild is stuck at %s' % (name, source, committed))
            else:
                problems.append('%s: nothing new at the source since %s' % (name, committed))
    print('%-6s %-12s %-12s %-12s' % ('set', 'source', 'built', 'committed'))
    for name, source, built, committed in rows:
        print('%-6s %-12s %-12s %-12s' % (name, source or '-', built or '-', committed or '-'))
    if problems:
        print('\nDATA HAS NOT ADVANCED')
        for p in problems:
            print(' - ' + p)
        return 1
    print('\nData advanced. Safe to publish.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
