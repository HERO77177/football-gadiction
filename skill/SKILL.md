---
name: football-gadiction
description: Forecast a football match between two national teams or European clubs. Use for "predict X vs Y", "who will win", or likely-score questions, including misspelled or Arabic team names.
---
# Football Gadiction (made by @engdrgad)

Run from the package folder: `node app/predict.js "<home>" "<away>" [--neutral] [--finals|--friendly] [--odds H,D,A]`

1. First team is at home unless `--neutral`. World Cup and continental finals: add `--finals`, and `--neutral` unless one team is the host.
2. Check `home` and `away` in the output are the teams meant. If `name_match` is under 0.8, confirm with the user.
3. If the user gives decimal odds for a club match, pass `--odds`. The blended forecast is more accurate than the engine alone.
4. Report the three chances, expected goals and top two or three scores. Use the numbers as printed; never invent xG, form, injuries or a "confidence" score.
5. Say how old the ratings are (`ratings_to`). If a key player is known to be out, say the engine does not account for it; do not adjust the number by feel.
6. If `backtested` is false (clubs from different countries), say so.
7. Do not recommend bets or stakes. In testing, betting on the engine's apparent edges lost about 10%.

If the team is not found, say so. Egyptian and Saudi leagues are not covered. To update ratings, run `sh refresh.sh`.

Tested accuracy: national teams 61% right result (8,808 matches), clubs 49% (56,686). Chances are well calibrated: 75% happens about 75% of the time.
