# Football Gadiction

A football match forecaster. Pick two national teams or two European clubs and it shows the chance of each result, the likely scores, and the evidence behind the numbers.

**Live at https://gadiction.pages.dev**

![Football Gadiction on gadiction.pages.dev, forecasting Brazil v Argentina](docs/preview.png)

## What it does

Choose two teams, say whether the first one is at home, and what kind of match it is. The page shows the home, draw and away chances on a pitch, the expected goals, the chance of three or more goals, the chance both teams score, the five most likely scorelines, every scoreline up to five goals, a rating history for both teams since 2008, the signals that moved the forecast, and the tests the model went through. For clubs you can enter bookmaker odds and the forecast blends them in.

A football match forecaster. Pick two national teams or two European clubs and it shows the chance of each result, the likely scores, and the evidence behind the numbers.

**Live at https://gadiction.pages.dev**

![Football Gadiction on gadiction.pages.dev, forecasting Brazil v Argentina](docs/preview.png)

## What it does

Choose two teams, say whether the first one is at home, and what kind of match it is. The page shows the home, draw and away chances on a pitch, the expected goals, the chance of three or more goals, the chance both teams score, the five most likely scorelines, every scoreline up to five goals, a rating history for both teams since 2008, the signals that moved the forecast, and the tests the model went through. For clubs you can enter bookmaker odds and the forecast blends them in.

`node app/predict.js` gives the same numbers as JSON for a single match.

## How the model works

Every result moves four numbers per team: an overall rating in the Elo style, an attack strength, a defence strength and, for clubs, a shots-on-target strength. Older results count for less, and the size of the competition decides how much a result moves a rating.

Two models read those numbers and the signals built from them. The first is a weighted linear model over the signals that survived a written adoption rule; the second is a set of decision trees that can find combinations the linear model cannot. Their outputs are blended with weights learned only from past forecasts whose results were already known, so nothing from the future leaks backwards. A goals model then spreads the result chances over exact scores, with a Dixon-Coles style correction for low-scoring results.

All of it was tested walk-forward: to forecast a season, the models were fitted only on matches played before it.

## The data

International results come from Mart Jurisoo's [international_results](https://github.com/martj42/international_results), every international match since 1872. The copy in this repository runs to 17 November 2026, which is the newest international match there is; the next window is March 2027.

Club results come from Adam Gabor's [Club-Football-Match-Data](https://github.com/xgabora/Club-Football-Match-Data), which draws on Football-Data.co.uk and ClubElo. That aggregate has not been pushed since early September 2026, so on its own it stops there while the season carries on. `src/clubfill.py` closes the gap: after the aggregate is downloaded it appends the matches the aggregate is missing straight from [Football-Data.co.uk](https://www.football-data.co.uk/englandm.php), which is the same upstream and updates every week. Team names and division codes match exactly, so a club keeps one identity and one rating. The ClubElo columns are not in those files, so the appended matches carry no ClubElo value, which the model treats as a flag rather than a hole. The copy in this repository runs to 28 December 2026.

Economic indicators come from the [Global Macro Database](https://github.com/KMueller-Lab/Global-Macro-Database), and feed one national-team signal that survived testing, country size and wealth.

The page shows the date its ratings run to beside the team picker, and `predict.js` prints it as `ratings_to`. A forecast is only as fresh as that date.

## What it does not model

Injuries, line-ups, suspensions, transfers since the last match, and news. If a key player is out, the number does not know.

National-team scores include extra time and exclude penalty shoot-outs. Clubs from different countries are compared with a separate cross-country rating, and that part was never backtested, because the data holds no European cup matches.

Club coverage is 22 divisions in 11 European countries. The Egyptian and Saudi leagues are not in the free data.

There is no expected-goals feed in the data. Goals for national teams, or 0.3 times shots on target for clubs, stand in for it.

It is not a betting tool. Bet365's own odds score better than this engine on club matches, and backing every bet the engine called good value lost about 10% of the money staked.

## How it scored

Locked test, matches the models never saw:

| | Matches | Right result | Log loss |
|---|---|---|---|
| National teams, 2018 to Nov 2026 | 8,808 | 61.0% | 0.855 |
| Clubs, 2019 to Sep 2026 | 56,686 | 49.2% | 1.014 |

Bet365's odds score 1.003 on clubs. Lower log loss is better, and it punishes confident mistakes.

## Run it locally

Serve the `app/` folder, because the page fetches its two ratings files:

```sh
python3 -m http.server -d app 8000
```

Then open <http://localhost:8000>. `app/Football_Gadiction.html` is the same app with the ratings baked in, so it also opens straight from disk and works offline.

From the command line:

```sh
node app/predict.js "egypt" "morocco" --neutral --finals
node app/predict.js "barcelona" "real madrid"
```

Options: `--neutral` for no home advantage, `--finals` or `--friendly` for national teams, `--odds 2.10,3.40,3.60` for home, draw and away decimal odds on club matches.

## Keeping the data current

`refresh.sh` downloads the newest results, refits the model and rebuilds the page. About five minutes, and no key of any kind:

```sh
pip install -r requirements.txt
sh refresh.sh
```

`.github/workflows/refresh.yml` runs it every Monday and commits the rebuilt ratings and page, so the published site follows the new results without anyone touching it. It can also be run by hand from the Actions tab. `backtest.sh` repeats the whole test suite in about fifteen minutes.

Two checks run before anything is committed. `src/freshness.py` compares the newest match at the source, in the rebuild and in the repository. A quiet week, where no source has anything newer than what is committed, is a green run that commits nothing. The job fails, and opens an issue, only when a source holds results the rebuild failed to use. `src/crosscheck.py` then compares finished World Cup and European Championship scorelines against football-data.org, using a free API key held as a repository secret, and fails on any disagreement. Both checks exist because a model that quietly serves old numbers is worse than one that says it is stuck.

A red run therefore always means something is actually wrong: the rebuild is behind its source, or the two sources disagree.

## Licence

Apache-2.0. See `LICENSE` and `NOTICE`.
