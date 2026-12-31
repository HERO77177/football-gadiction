# Adopt rule (written 27 December 2026, before any candidate was run)

Same discipline as the Psychohistory Predictor's ADOPT_RULE.md, adapted to football.

**Forecast.** Home win / draw / away win after 90 minutes (national-team scores in the source include extra time, not shoot-outs).
**Walk-forward.** To forecast year T, models are fitted only on matches played before 1 January of T. Ratings use only matches on earlier dates.

| | Development (used to choose) | Locked test (run once, after choosing) |
|---|---|---|
| National teams | 2006-2017, blocks 06-08, 09-11, 12-14, 15-17 | 2018 to Nov 2026 |
| Clubs, 22 European divisions | 2010-2018, blocks 10-12, 13-14, 15-16, 17-18 | 2019 to Sep 2026 |

**Score.** Mean log loss (primary) and ranked probability score (RPS). Lower is better.

**Adopt a candidate only if all hold on development data**
1. Log loss falls, and the 95% interval of the paired difference (bootstrap over match weeks) is entirely below zero.
2. Log loss falls in at least three of the four blocks.
3. RPS does not rise.

Each candidate is added to the current model one at a time. Those that pass are then added together; that joint model is run once on the test period and reported whatever it shows. Every candidate is logged in out/changelog.csv, adopted or not.
