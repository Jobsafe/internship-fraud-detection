"""
Fraud Detection in Internship Applications
Step 1: Create sample application data (replace with real data if you have it)
Step 2: Rule checks - duplicates, rapid submissions, inconsistent data
Step 3: Machine learning - Isolation Forest and K-Means to find unusual applications
Step 4: Alerts - combine everything into HIGH / MEDIUM alerts with clear reasons
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

OUT = Path(__file__).parent
np.random.seed(1)

# ============ STEP 1: DATA (SAMPLE) ============
# To use real data, skip this step and do:  df = pd.read_csv("your_file.csv")
first = ["Ali", "Sara", "Bilal", "Ayesha", "Usman", "Hina", "Zain", "Maryam", "Hamza", "Fatima",
         "Omar", "Noor", "Saad", "Iqra", "Danish", "Rabia", "Farhan", "Amna", "Kamran", "Laiba"]
last = ["Khan", "Ahmed", "Shah", "Ali", "Malik", "Iqbal", "Yousafzai", "Afridi", "Butt", "Raza"]
unis = ["University of Peshawar", "IMSciences", "UET Peshawar", "Islamia College", "Abasyn University",
        "COMSATS Abbottabad", "Qurtuba University", "Gomal University"]

rows, start = [], pd.Timestamp("2026-12-01 09:00")
for i in range(180):                                   # genuine applications
    name = f"{np.random.choice(first)} {np.random.choice(last)}"
    rows.append({
        "name": name,
        "email": f"{name.lower().replace(' ', '.')}{np.random.randint(10, 999)}@gmail.com",
        "phone": f"03{np.random.randint(0, 5)}{np.random.randint(10000000, 99999999)}",
        "university": np.random.choice(unis),
        "age": np.random.randint(20, 27),
        "cgpa": round(np.random.uniform(2.3, 3.9), 2),
        "graduation_year": 2026 + np.random.randint(0, 3),
        "ip_address": f"39.{np.random.randint(40, 60)}.{np.random.randint(1, 254)}.{np.random.randint(1, 254)}",
        "time_taken_sec": int(np.random.normal(420, 120)),
        "submitted_at": start + pd.Timedelta(minutes=int(np.random.randint(0, 60 * 24 * 6))),
        "is_fake": 0,
    })
df = pd.DataFrame(rows)

fake = []
for idx in df.sample(8, random_state=2).index:          # (a) duplicates
    r = df.loc[idx].to_dict()
    r["name"] = r["name"].replace("a", "aa", 1)
    r["submitted_at"] = r["submitted_at"] + pd.Timedelta(hours=int(np.random.randint(1, 30)))
    r["is_fake"] = 1
    fake.append(r)
t0 = pd.Timestamp("2026-12-04 02:10")
for k in range(10):                                     # (b) rapid submissions from one IP
    fake.append({
        "name": f"{np.random.choice(first)} {np.random.choice(last)}",
        "email": f"user{np.random.randint(1000, 9999)}@mailinator.com",
        "phone": f"03{np.random.randint(0, 5)}{np.random.randint(10000000, 99999999)}",
        "university": np.random.choice(unis), "age": np.random.randint(20, 27),
        "cgpa": round(np.random.uniform(3.0, 3.9), 2), "graduation_year": 2027,
        "ip_address": "103.77.12.9", "time_taken_sec": int(np.random.randint(15, 45)),
        "submitted_at": t0 + pd.Timedelta(minutes=k * 2), "is_fake": 1})
for age, cgpa, gy in [(16, 3.9, 2024), (19, 4.6, 2020), (58, 3.5, 2027),
                      (21, 5.0, 2025), (17, 3.2, 2019), (23, 4.4, 2026)]:   # (c) inconsistent data
    fake.append({
        "name": f"{np.random.choice(first)} {np.random.choice(last)}",
        "email": f"test{np.random.randint(100, 999)}@yopmail.com",
        "phone": f"03{np.random.randint(0, 5)}{np.random.randint(10000000, 99999999)}",
        "university": np.random.choice(unis), "age": age, "cgpa": cgpa, "graduation_year": gy,
        "ip_address": f"39.{np.random.randint(40, 60)}.{np.random.randint(1, 254)}.{np.random.randint(1, 254)}",
        "time_taken_sec": int(np.random.randint(60, 200)),
        "submitted_at": start + pd.Timedelta(minutes=int(np.random.randint(0, 60 * 24 * 6))), "is_fake": 1})

df = pd.concat([df, pd.DataFrame(fake)], ignore_index=True)
df["time_taken_sec"] = df["time_taken_sec"].clip(lower=10)
df = df.sample(frac=1, random_state=5).reset_index(drop=True)
df.insert(0, "application_id", [f"APP{i:03d}" for i in range(1, len(df) + 1)])
df.drop(columns="is_fake").to_csv(OUT / "applications.csv", index=False)   # the file mentors would see
print(f"Applications: {len(df)}  (planted fake ones, hidden from the model: {df['is_fake'].sum()})\n")

# ============ STEP 2: RULE CHECKS ============
df["dup_email"] = df["email"].duplicated(keep=False)
df["dup_phone"] = df["phone"].duplicated(keep=False)
df["ip_count"] = df["ip_address"].map(df["ip_address"].value_counts())
df["same_ip_many"] = df["ip_count"] >= 3
df["too_fast"] = df["time_taken_sec"] < 60
df["bad_cgpa"] = df["cgpa"] > 4.0
df["bad_age"] = (df["age"] < 18) | (df["age"] > 40)
df["bad_grad"] = df["graduation_year"] < 2026
df["temp_email"] = df["email"].str.contains("mailinator|yopmail", case=False)

reason_names = {"dup_email": "duplicate email", "dup_phone": "duplicate phone",
                "same_ip_many": "many applications from same IP", "too_fast": "form filled too fast",
                "bad_cgpa": "CGPA above 4.0", "bad_age": "impossible age",
                "bad_grad": "graduation year too early", "temp_email": "temporary email"}
rule_cols = list(reason_names)
df["rule_flags"] = df[rule_cols].sum(axis=1)
df["rule_alert"] = df["rule_flags"] >= 1
print("RULE CHECKS (how many rows broke each rule)")
print(df[rule_cols].sum().rename(index=reason_names).to_string(), "\n")

# ============ STEP 3: MACHINE LEARNING ============
df["grad_gap"] = df["graduation_year"] - 2026
df["dup_count"] = np.maximum(df.groupby("email")["email"].transform("count"),
                             df.groupby("phone")["phone"].transform("count"))
ml_features = ["time_taken_sec", "ip_count", "age", "cgpa", "grad_gap", "dup_count"]
X = StandardScaler().fit_transform(df[ml_features])   # put all columns on the same scale

# 3a) Isolation Forest: rows that are easy to isolate are unusual
iso = IsolationForest(n_estimators=200, contamination=0.12, random_state=42).fit(X)
df["iso_flag"] = iso.predict(X) == -1
df["iso_score"] = -iso.score_samples(X)               # higher = more unusual

# 3b) K-Means: group applications, then flag the ones far from their group centre
km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
df["cluster"] = km.labels_
df["km_distance"] = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
df["km_flag"] = df["km_distance"] >= df["km_distance"].quantile(0.88)   # top 12% farthest

def evaluate(name, flag):
    tp = int((flag & (df["is_fake"] == 1)).sum()); fp = int((flag & (df["is_fake"] == 0)).sum())
    fn = int((~flag & (df["is_fake"] == 1)).sum())
    print(f"{name:<14} flagged {int(flag.sum()):>3} | caught {tp:>2} of {int(df['is_fake'].sum())} fake "
          f"| false alarms {fp:>2} | precision {tp/max(tp+fp,1):.2f} | recall {tp/(tp+fn):.2f}")

print("HOW WELL EACH METHOD FINDS THE FAKE ONES (checked against the planted labels)")
evaluate("Rules", df["rule_alert"]); evaluate("Isolation Forest", df["iso_flag"]); evaluate("K-Means", df["km_flag"])

# ============ STEP 4: ALERTS ============
df["methods_flagged"] = df[["rule_alert", "iso_flag", "km_flag"]].sum(axis=1)
df["alert_level"] = pd.cut(df["methods_flagged"], bins=[-1, 0, 1, 3], labels=["OK", "MEDIUM", "HIGH"])
df["reasons"] = df.apply(lambda r: ", ".join([reason_names[c] for c in rule_cols if r[c]] +
                         (["unusual pattern (Isolation Forest)"] if r["iso_flag"] else []) +
                         (["far from normal group (K-Means)"] if r["km_flag"] else [])), axis=1)
evaluate("Combined (any)", df["methods_flagged"] >= 1); evaluate("HIGH alerts", df["alert_level"] == "HIGH")
print("\nALERT LEVELS\n", df["alert_level"].value_counts().reindex(["HIGH", "MEDIUM", "OK"]).to_string())

report = df[df["alert_level"] != "OK"].sort_values(["methods_flagged", "iso_score"], ascending=False)
report[["application_id", "name", "email", "ip_address", "alert_level", "reasons"]].to_csv(
    OUT / "alerts_report.csv", index=False)

print("\nSAMPLE ALERTS")
for _, r in report[report["alert_level"] == "HIGH"].head(5).iterrows():
    print(f"ALERT [HIGH] {r['application_id']} ({r['name']}): {r['reasons']}")
print("\nGenuine applicants wrongly given a HIGH alert:", int(((df['alert_level'] == 'HIGH') & (df['is_fake'] == 0)).sum()))

# ============ CHARTS ============
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
col = {"OK": "#9AA5B1", "MEDIUM": "#E0A030", "HIGH": "#C0504D"}
fig, ax = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Fraud Detection in Internship Applications (sample data)", fontsize=15, fontweight="bold")

for lvl in ["OK", "MEDIUM", "HIGH"]:
    d = df[df["alert_level"] == lvl]
    ax[0, 0].scatter(d["time_taken_sec"], d["ip_count"], c=col[lvl], label=lvl, s=40 if lvl != "OK" else 20, alpha=.8)
ax[0, 0].set_xlabel("Seconds taken to fill the form"); ax[0, 0].set_ylabel("Applications from same IP")
ax[0, 0].set_title("Fast forms + same IP = bots", fontweight="bold"); ax[0, 0].legend(title="Alert")

ax[0, 1].hist(df.loc[df["is_fake"] == 0, "iso_score"], bins=25, alpha=.7, color="#2E75B6", label="Genuine")
ax[0, 1].hist(df.loc[df["is_fake"] == 1, "iso_score"], bins=25, alpha=.7, color="#C0504D", label="Fake")
ax[0, 1].set_xlabel("Isolation Forest score (higher = more unusual)"); ax[0, 1].set_ylabel("Applications")
ax[0, 1].set_title("Isolation Forest scores", fontweight="bold"); ax[0, 1].legend()

p = PCA(n_components=2, random_state=0).fit_transform(X)
sc = ax[1, 0].scatter(p[:, 0], p[:, 1], c=df["cluster"], cmap="tab10", s=25, alpha=.8)
ax[1, 0].scatter(p[df["km_flag"], 0], p[df["km_flag"], 1], facecolors="none", edgecolors="black", s=90, label="K-Means outlier")
ax[1, 0].set_xlabel("Component 1"); ax[1, 0].set_ylabel("Component 2")
ax[1, 0].set_title("K-Means clusters (2D view)", fontweight="bold"); ax[1, 0].legend()

lv = df["alert_level"].value_counts().reindex(["HIGH", "MEDIUM", "OK"])
bars = ax[1, 1].bar(lv.index.astype(str), lv.values, color=[col[k] for k in lv.index])
for b, v in zip(bars, lv.values):
    ax[1, 1].text(b.get_x() + b.get_width() / 2, v + 2, str(v), ha="center")
ax[1, 1].set_title("Alerts raised", fontweight="bold"); ax[1, 1].set_ylabel("Applications")
plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.savefig(OUT / "fraud_dashboard.png", dpi=150)
