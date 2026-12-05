# NBA Game Predictor 2026

Completed games run from 2025-10-21 through 2026-12-04. stats.nba.com leaguegamefinder is the score source for the 2025-26 regular season, the 2025-26 playoffs, and the 2026-27 regular season. ESPN team schedules supply the upcoming schedule and venues. Team abbreviations follow stats.nba.com. A sportsbook is not called. Refresh is manual. This does not price a bet.

Run `python scripts/refresh_today.py` during the season. The script keeps results through its as-of date, 2026-12-04. Run `python scripts/validate_artifacts.py` after a refresh.

Last refresh 2026-12-04. Training rows 1625. In-sample accuracy 0.6868. Holdout accuracy from 2026-10-20 is 0.6380 on 326 test games after 1299 earlier games. Recent form and the points blend are used only when they improve that holdout. This does not price a bet.

Output files use the same seeds columns as nfl_game_predictor: date, away, home, home_win_prob, predicted_points, spread_line, total_line, lean, line. spread_line and total_line are blank. The line column says this is not a bet.
