# Sports suite status

Checked 2026-12-04. These are win probabilities and score projections. They are not live book prices and they are not bets.

| Sport | Repo | Last final | Next games | High confidence | Holdout accuracy | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| NFL | nfl_game_predictor | 2026-12-03 | 13 | 8 | 0.6420 from 2026-09-01 | 18 features. In-sample accuracy 0.6796 on 437 rows. Completed rows 465. Sleeper week 13, regular season 2026. The points blend was adopted. Points allowed and recent form were tested and not adopted. Blend MAE 12.186. Thursday of Week 13 is final. Later Week 13 games are in the next-game file. |
| NCAA | ncaa_football_game_predictor | 2026-12-04 | 9 | 2 | 0.7237 from 2026-08-01 | 12 features. In-sample accuracy 0.7182 on 1696 rows. Completed rows 1850, including 892 games from the 2026 regular season. Recent form and the points blend were adopted. Four games dated 2026-12-04 were not final. Next window runs through 2026-12-11. |
| NBA | nba_game_predictor | 2026-12-04 | 25 | 6 | 0.6380 from 2026-10-20 | 12 features. In-sample accuracy 0.6868 on 1625 rows. Completed rows 1641. Recent form and the points blend were adopted. stats.nba.com returned the team log and 490 player rows. One ESPN final, 2025-12-16 SAS at NYK 113-124, is still absent from the league log. |
| MLB | mlb_game_predictor | 2026-10-28 | 0 | 0 | 0.5475 from 2026-09-01 | 23 features. 4946 finals from 2025-03-18. The schedule was checked through 2026-12-04. The 2026 season is over. The rs_14 blend was rejected. Total MAE 3.256. Calibrated-threshold accuracy 0.5425. |
| NFL scores | nfl-scores | 2026-12-03 |  |  |  | 180 completed 2026 games from 2026-09-09. One tie, 2026-10-11 NYG at WAS 27-27. No model and no odds. |
| MLB predictions | mlb-predictions | 2026-10-28 |  |  |  | 2469 finals from 2026-03-25. The schedule was checked through 2026-12-04. No new finals. |
| MLB run line | mlb-runline | 2026-10-28 |  |  |  | 9889 finals from 2023-03-30. The schedule was checked through 2026-12-04. No new finals. |
