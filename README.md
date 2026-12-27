# Fraud Detection in Internship Applications

Finding fake or suspicious internship applications using simple rules and machine learning (Isolation Forest and K-Means), and raising alerts with clear reasons.

## Objective
Identify anomalies in internship applications to prevent fake entries.

## What this project does
1. **Rule checks** for duplicate entries, rapid submissions, and inconsistent data
2. **Isolation Forest** to find applications that look unusual compared with the rest
3. **K-Means clustering** to group applications and spot ones that sit far from the normal group
4. **Alerts**: each suspicious application gets a HIGH or MEDIUM alert with the reasons written out

## Dashboard
![Fraud dashboard](fraud_dashboard.png)

## The data
204 sample applications: 180 genuine and 24 fake ones I planted on purpose (8 duplicates, 10 rapid submissions from one IP, 6 with inconsistent data). The model never sees which ones are fake. I only use that information afterwards to check how well each method works.

Columns: application ID, name, email, phone, university, age, CGPA, graduation year, IP address, time taken to fill the form, and submission time.

## Rule checks
| Rule | Rows flagged |
|---|---|
| Duplicate email | 16 |
| Duplicate phone | 16 |
| 3 or more applications from the same IP | 10 |
| Form filled in under 60 seconds | 10 |
| CGPA above 4.0 | 3 |
| Impossible age (under 18 or over 40) | 3 |
| Graduation year too early | 4 |
| Temporary email (Mailinator, Yopmail) | 16 |

Duplicates are counted as pairs, so 16 rows means 8 pairs (the copy and the original). Both are flagged so a person can check which one is genuine.

## Results
| Method | Flagged | Fake caught (of 24) | False alarms | Precision | Recall |
|---|---|---|---|---|---|
| Rules | 32 | 24 | 8 | 0.75 | 1.00 |
| Isolation Forest | 25 | 18 | 7 | 0.72 | 0.75 |
| K-Means (far from centre) | 26 | 7 | 19 | 0.27 | 0.29 |
| **HIGH alerts** (2 or more methods agree) | 26 | 19 | 7 | 0.73 | 0.79 |

- **Precision** = of the applications flagged, how many were really fake
- **Recall** = of the fake applications, how many were found

## What I learned
- **Rules caught all 24 fake ones**, but only because the fake patterns are the ones the rules were written for. A new kind of fraud would slip past them.
- **Isolation Forest found 18 of 24 without being given any rules.** It is useful for catching unusual cases the rules don't cover.
- **K-Means was weak at flagging outliers (precision 0.27).** However, it did put the 10 rapid submissions into their own cluster, which shows it is better at grouping similar applications than at flagging single odd ones.
- **Combining methods works best.** A HIGH alert (2 or more methods agree) gave fewer false alarms than flagging anything any method found.
- In real use, flagged applications should be **reviewed by a person**, not rejected automatically. 7 genuine applicants got a HIGH alert, mostly the originals in duplicate pairs.

## Alerts
Every flagged application is saved in `alerts_report.csv` with its alert level and reasons. Example:

> ALERT [HIGH] APP003: impossible age, graduation year too early, temporary email, unusual pattern (Isolation Forest), far from normal group (K-Means)

| Level | Meaning |
|---|---|
| HIGH | 2 or more methods flagged it. Review first |
| MEDIUM | 1 method flagged it. Review if time allows |
| OK | Nothing flagged |

## Files
| File | Description |
|---|---|
| `fraud_detection.py` | The full project: data, rules, machine learning, alerts, charts |
| `applications.csv` | The sample applications |
| `alerts_report.csv` | All flagged applications with level and reasons |
| `fraud_dashboard.png` | Charts |
| `requirements.txt` | Python libraries needed |

## How to run
```
pip install -r requirements.txt
python fraud_detection.py
```

## Limits
- The data is **sample data**, not real applications
- The settings (3 applications per IP, 60 seconds, 12% expected fake) are my choices and should be tuned on real data
- Isolation Forest was told to expect about 12% unusual rows. Real data would need a different setting

## Tools
Python, Pandas, NumPy, Matplotlib, scikit-learn
