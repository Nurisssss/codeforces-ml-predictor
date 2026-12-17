# Does more data help?

Model: letter + division (no statement). Test set: the held-out contests of `cfpredict.train`. Contest ids grow with time (500: Dec 2014, 1000: Jun 2018, 1300: Feb 2020, 1600: Oct 2021, 1800: Mar 2023, 1936: Feb 2024).

| trained on contests with id ≥ | problems | test MAE |
|---|---|---|
| 0 | 10841 | 215 |
| 500 | 8738 | 214 |
| 1000 | 6606 | 207 |
| 1300 | 5150 | 203 |
| 1600 | 3680 | 199 |
| 1800 | 2536 | 200 |
| 1936 | 1740 | 192 |
