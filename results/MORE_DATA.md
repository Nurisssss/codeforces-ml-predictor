# Does more data help?

Model: letter + division (no statement). Test set: the held-out contests of `cfpredict.train`. Contest ids grow with time (500: Dec 2014, 1000: Jun 2018, 1300: Feb 2020, 1600: Oct 2021, 1800: Mar 2023, 1936: Feb 2024).

| trained on contests with id ≥ | problems | test MAE |
|---|---|---|
| 0 | 10833 | 203 |
| 500 | 8730 | 191 |
| 1000 | 6598 | 180 |
| 1300 | 5142 | 174 |
| 1600 | 3672 | 171 |
| 1800 | 2528 | 174 |
| 1936 | 1732 | 173 |
