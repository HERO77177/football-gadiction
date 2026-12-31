#!/bin/sh
# Copyright 2026 M. K. Gad | https://github.com/HERO77177/football-gadiction
# Repeats every test. Run refresh.sh once first. About 15 minutes. New results will shift the numbers slightly.
set -e; cd "$(dirname "$0")/src"; export QA_DATA="$PWD/../cache" OLD="$PWD/../old"; G=../cache/gmd/data/final
python3 leak.py; python3 dev.py intl $G; python3 dev.py club $G; python3 test.py intl $G; python3 test.py club $G; python3 noodds.py; python3 market.py; python3 goals.py; python3 neutral.py; python3 parity.py $G
