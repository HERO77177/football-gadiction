# Football Gadiction

A football match forecaster for national teams and European clubs. Pick two teams and it shows the chance of a home win, a draw and an away win, the likely scores, the chance of three or more goals and of both teams scoring, each team's rating history, and the backtest behind the numbers.

**Live at https://gadiction.pages.dev**

Everything runs in the browser. **No API key, no account and no server:** every forecast is computed locally from the two ratings files in `app/`. The page's only outside request is its web fonts from Google Fonts.

## Run it locally

Serve the `app/` folder (the page fetches `data_intl.json` and `data_club.json`, so it needs a web server rather than a `file://` open):

```sh
python3 -m http.server -d app 8000
```

Then open <http://localhost:8000>.

`app/Football_Gadiction.html` is the same app with the ratings baked in, so it also opens straight from disk and works offline.

From the command line:

```sh
node app/predict.js "egypt" "morocco" --neutral --finals
node app/predict.js "barcelona" "real madrid"
```

Options: `--neutral` (no home advantage), `--finals` or `--friendly` (national teams), `--odds 2.10,3.40,3.60` (club matches, home/draw/away decimal odds). The output is JSON and includes `ratings_to`, the date the ratings run to.

## How the numbers are made

- **Ratings.** Every result since 1950 (national teams) or 2000 (clubs) moves four numbers: overall rating, attack, defence and, for clubs, shots on target.
- **Two models.** One weighs the ratings, the team life cycle and the other signals that passed a written rule. The other uses decision trees to find combinations.
- **One blend.** The two are joined with weights learned only from past forecasts whose results are already known.
- **Scores.** A goals model spreads the result chances over exact scores, with a Dixon-Coles style correction.

`rules/ADOPT_RULE.md` is the rule that decides whether a new signal is kept, written before any candidate was tested. `out/` holds every result, including the ideas that were dropped.

## Where the data comes from, and how it is rebuilt

`refresh.sh` downloads the newest results, refits the frozen model and rebuilds the page. About five minutes, and no key of any kind:

```sh
pip install -r requirements.txt
sh refresh.sh
```

Sources:

- Mart Jurisoo, international football results: [martj42/international_results](https://github.com/martj42/international_results). Checked on 31 December 2026: last commit 23 November 2026, newest match 17 November 2026. That is the newest international match anywhere, since the next window is March 2027.
- Adam Gabor, Club Football Match Data: [xgabora/Club-Football-Match-Data](https://github.com/xgabora/Club-Football-Match-Data), which draws on Football-Data.co.uk and ClubElo. Checked on 31 December 2026: last push 6 September 2026, newest match 3 September 2026, so the aggregate has been standing still for about four months. Football-Data.co.uk, its upstream, already carries 2026/27 league results to 31 October 2026. Reading that upstream directly for club results is the next step; until then the club ratings stop at 3 September 2026.
- Global Macro Database: [KMueller-Lab/Global-Macro-Database](https://github.com/KMueller-Lab/Global-Macro-Database)

Each source keeps its own terms; check them before commercial use. Free data can stop or change.

The page shows the date the ratings run to next to the team picker, and `node app/predict.js` prints the same date as `ratings_to`, so a forecast always carries its own age.

A GitHub Actions workflow, `.github/workflows/refresh.yml`, runs `refresh.sh` every Monday and commits the rebuilt ratings and page, so the published site follows the new results without anyone touching it. It can also be run by hand from the Actions tab. `backtest.sh` repeats the whole test suite (about 15 minutes).

The workflow will not publish a rebuild that is behind its source. `src/freshness.py` compares the newest match at the source, in the rebuild and in the repository. A quiet week, where no source has anything newer than the committed data, is a green run that commits nothing. The job fails, and opens an issue, only when a source holds results the rebuild failed to use, or when the cross-check disagrees with football-data.org. So a red run always means something is actually wrong.

## What it has scored

Locked test, matches the engine never saw:

| | Matches | Right result | Log loss |
|---|---|---|---|
| National teams, 2018 to Nov 2026 | 8,808 | 61.0% | 0.855 |
| Clubs, 2019 to Sep 2026 | 56,686 | 49.2% | 1.014 |

Bet365's own odds score 1.003 on clubs, better than this engine, and backing every bet the engine called good value lost money. Do not use it to bet.

## Limits

- It does not know injuries, line-ups, suspensions, transfers or news.
- National-team scores include extra time.
- Clubs from different countries are compared with a cross-country rating that was never backtested, because the data has no European cup matches.
- Club data covers 22 divisions in 11 European countries. The Egyptian and Saudi leagues are not in it.
- One input is a stand-in: there is no xG feed in the data, so goals (national teams) or 0.3 x shots on target (clubs) are used.

## Licence

Apache-2.0. See `LICENSE` and `NOTICE`.
