Run python scripts/refresh_today.py during the season. It does not run on a timer.

Completed scores are team rows from stats.nba.com leaguegamefinder. 2025-26 Regular Season: 1230 games 2025-26 Playoffs: 85 games 2026-27 Regular Season: 326 games ESPN schedules are used for venues and for games that have not been played. ESPN marks some postponed games as post with a 0-0 score. Those games are not stored. ESPN finals matched 1641, mismatched 0, missing from stats.nba.com 1. The ESPN final dated 2025-12-16, SAS at NYK, 113-124, is not in the league log, so it is not stored. Player totals are the 2026-27 per-game base table from stats.nba.com. Form uses only earlier games: win rate, points scored, points allowed, rest days, and the last four games when that check improves the holdout. A game does not train on its own score. The published home_win_prob on a completed game is in-sample. The held-out accuracy below is a separate fit. The win model is a ridge classifier. Points use linear regression. A half-weight of prior points per game, or a residual on top of prior points per game, is used only when that choice lowers the holdout total error. Opponent win rate is the other side's prior win rate.

There is no recorded public closing line in this table. spread_line and total_line are blank. The line column says this is not a bet. This does not price a bet.

ESPN abbreviations GS, NO, NY, SA, UTAH, and WSH are stored as GSW, NOP, NYK, SAS, UTA, and WAS.

Completed rows: 1641
2026-27 regular-season games: 326
2025-26 playoff games: 85
Zero-score rows stored: 0
Training rows: 1625
Feature count: 12
Minimum date: 2025-10-21
Maximum date: 2026-12-04
Next games through 2026-12-11: 25
Next games with home_win_prob: 25
Held-out games from 2026-10-20: 326 of 1299 training rows, accuracy 0.6380
In-sample accuracy: 0.6868 on 1625 scored rows
High-confidence next games: 6
Baseline holdout: accuracy 0.6258, total MAE 19.255, prior-points blend MAE 17.040, residual MAE 19.255, 326 test games after 1299 earlier games
Recent-form holdout: accuracy 0.6380, total MAE 19.229, prior-points blend MAE 17.006, residual MAE 19.229, 326 test games after 1299 earlier games
Recent form adopted: yes
Points blend adopted: yes
Points method: blend
Current-season team rows: 30. Counting stats sum the saved team log and 0 later ESPN box scores. Each box score's points match the completed file. oreb, dreb, reb, ast, stl, blk, tov, and pf are per game. Shot makes are season totals.
Player rows: 490
