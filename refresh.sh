#!/bin/sh
# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
# Downloads the newest results, refits the frozen model and rebuilds the page. About 5 minutes. Needs Python 3 and git.
set -e; cd "$(dirname "$0")"; mkdir -p cache; export QA_DATA="$PWD/cache"
I=https://raw.githubusercontent.com/martj42/international_results/master; C=https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data-2000-2025/main/data
for f in results goalscorers shootouts; do curl -fsSL -o cache/$f.csv $I/$f.csv; done; mv cache/results.csv cache/intl.csv
for f in Matches EloRatings; do curl -fsSL -o cache/$f.csv $C/$f.csv; done
# The aggregate lags its own upstream by weeks; append what Football-Data.co.uk already has.
python3 src/clubfill.py cache
if [ ! -d cache/gmd/data ]; then mkdir -p cache/gmd; (cd cache/gmd; git init -q; git remote add origin https://github.com/KMueller-Lab/Global-Macro-Database 2>/dev/null || true; git sparse-checkout set --no-cone '/data/final/chainlinked_rGDP_USD.dta' '/data/final/chainlinked_infl.dta' '/data/final/chainlinked_pop.dta' '/data/final/*Crisis.dta'; git fetch -q --depth 1 --filter=blob:none origin 2930dade4a9afefee614eb79091b6de3d90933e3; git checkout -q FETCH_HEAD); fi
cd src; python3 export.py ../cache/gmd/data/final; python3 page.py; echo "Open app/Football_Gadiction.html"
