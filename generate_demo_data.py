"""
generate_demo_data.py
======================
Membuat 6 file CSV demo di folder data/ dengan properti statistik yang
meniru hasil asli notebook "Data Mining - Kelompok 7" (UCI Bank Marketing
Dataset, 45.211 nasabah, K=4 cluster, min_support=0.05, min_lift=1.3, dst).

File ini HANYA dipakai sebagai fallback supaya dashboard bisa langsung
dijalankan tanpa harus punya data asli dulu. Begitu kamu sudah menjalankan
cell export CSV di akhir notebook (cell "EXPORT CSV UNTUK DASHBOARD"),
copy 6 file csv aslinya ke folder data/ dan file demo ini akan otomatis
digantikan/diabaikan.

Jalankan manual: python generate_demo_data.py
"""

import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_TOTAL = 5000          # demo dipersempit dari 45.211 -> 5.000 baris (proporsi sama)
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

CLUSTER_INFO = {
    0: {
        "name": "New / Cold Customers",
        "share": 0.55,
        "age": (36, 10), "balance": (700, 900), "duration": (180, 90),
        "campaign": (2.5, 1.5), "pdays": (10, 15), "previous": (0.3, 0.5),
        "pct_housing": 45, "pct_subscribed": 8,
    },
    1: {
        "name": "Loan-Oriented Active Customers",
        "share": 0.22,
        "age": (39, 9), "balance": (450, 500), "duration": (210, 100),
        "campaign": (3.0, 1.8), "pdays": (15, 20), "previous": (0.5, 0.7),
        "pct_housing": 78, "pct_subscribed": 10,
    },
    2: {
        "name": "High-Value Successful Customers",
        "share": 0.15,
        "age": (45, 12), "balance": (3800, 2500), "duration": (260, 120),
        "campaign": (2.0, 1.2), "pdays": (120, 60), "previous": (2.5, 1.5),
        "pct_housing": 35, "pct_subscribed": 55,
    },
    3: {
        "name": "Highly Engaged Long-Term Customers",
        "share": 0.08,
        "age": (41, 11), "balance": (900, 1100), "duration": (520, 200),
        "campaign": (5.5, 2.5), "pdays": (200, 80), "previous": (4.0, 2.0),
        "pct_housing": 50, "pct_subscribed": 30,
    },
}

JOBS = ["admin", "blue-collar", "technician", "management", "services",
        "retired", "self-employed", "entrepreneur", "unemployed", "student", "housemaid"]
MARITAL = ["married", "single", "divorced"]
EDUCATION = ["primary", "secondary", "tertiary", "unknown"]


def _sample_cluster_rows(cid, info, n):
    age = np.clip(RNG.normal(*info["age"], n), 18, 95).round().astype(int)
    balance = np.clip(RNG.normal(*info["balance"], n), -3000, None).round().astype(int)
    duration = np.clip(RNG.normal(*info["duration"], n), 5, None).round().astype(int)
    campaign = np.clip(RNG.normal(*info["campaign"], n), 1, None).round().astype(int)
    pdays = np.where(RNG.random(n) < 0.6, -1,
                      np.clip(RNG.normal(*info["pdays"], n), 1, None).round().astype(int))
    previous = np.clip(RNG.normal(*info["previous"], n), 0, None).round().astype(int)

    housing = RNG.random(n) < (info["pct_housing"] / 100)
    subscribed = RNG.random(n) < (info["pct_subscribed"] / 100)
    loan = RNG.random(n) < 0.16

    job_p = np.ones(len(JOBS))
    if cid == 1:
        job_p[JOBS.index("blue-collar")] *= 4
    if cid == 2:
        job_p[JOBS.index("retired")] *= 5
        job_p[JOBS.index("management")] *= 2
    job_p = job_p / job_p.sum()

    df = pd.DataFrame({
        "age": age,
        "balance": balance,
        "duration": duration,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "job": RNG.choice(JOBS, size=n, p=job_p),
        "marital": RNG.choice(MARITAL, size=n, p=[0.6, 0.28, 0.12]),
        "education": RNG.choice(EDUCATION, size=n, p=[0.15, 0.51, 0.29, 0.05]),
        "housing": np.where(housing, "yes", "no"),
        "loan": np.where(loan, "yes", "no"),
        "y": np.where(subscribed, "yes", "no"),
        "cluster": cid,
    })
    return df


def build_cluster_result():
    frames = []
    for cid, info in CLUSTER_INFO.items():
        n = int(round(N_TOTAL * info["share"]))
        frames.append(_sample_cluster_rows(cid, info, n))
    df = pd.concat(frames, ignore_index=True)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def build_cluster_summary(cluster_result):
    rows = []
    total = len(cluster_result)
    for cid, info in CLUSTER_INFO.items():
        sub = cluster_result[cluster_result["cluster"] == cid]
        rows.append({
            "cluster": cid,
            "cluster_name": info["name"],
            "size": len(sub),
            "avg_age": round(sub["age"].mean(), 2),
            "avg_balance": round(sub["balance"].mean(), 2),
            "avg_duration": round(sub["duration"].mean(), 2),
            "avg_campaign": round(sub["campaign"].mean(), 2),
            "avg_pdays": round(sub["pdays"].mean(), 2),
            "avg_previous": round(sub["previous"].mean(), 2),
            "pct_housing": round((sub["housing"] == "yes").mean() * 100, 2),
            "pct_subscribed": round((sub["y"] == "yes").mean() * 100, 2),
            "pct_of_total": round(len(sub) / total * 100, 2),
        })
    return pd.DataFrame(rows)


def build_outlier_result(cluster_result):
    df = cluster_result[["age", "balance", "duration", "campaign", "pdays", "previous", "cluster"]].copy()
    n = len(df)

    # Isolation-forest-like anomaly score: lebih negatif utk cluster 3 (paling "aneh")
    base_score = RNG.normal(0.05, 0.08, n)
    cluster_penalty = df["cluster"].map({0: 0.0, 1: -0.02, 2: -0.05, 3: -0.12}).to_numpy()
    anomaly_score = base_score + cluster_penalty
    anomaly_score = anomaly_score.round(4)

    # target sekitar 5% outlier keseluruhan, proporsi lebih tinggi di cluster 2 & 3
    threshold = np.quantile(anomaly_score, 0.05)
    is_outlier = anomaly_score <= threshold

    df["anomaly_score"] = anomaly_score
    df["Outlier"] = np.where(is_outlier, "Outlier", "Normal")
    return df


REASON_TEMPLATES = [
    ("Rare Legitimate Case",
     "Saldo rekening jauh lebih tinggi dibandingkan mayoritas nasabah. Kemungkinan merupakan nasabah "
     "bernilai tinggi (high-value customer), bukan kesalahan pencatatan data."),
    ("Potential Risk Signal",
     "Nasabah memiliki saldo negatif tetapi telah dihubungi berkali-kali (previous/campaign tinggi). "
     "Mengindikasikan pemasaran intensif dengan potensi konversi rendah."),
    ("Needs Further Investigation",
     "Durasi percakapan jauh lebih panjang dibanding mayoritas nasabah. Belum dapat dikategorikan "
     "sebagai risiko bisnis maupun kesalahan data secara langsung."),
]


def build_outlier_classification(outlier_result, cluster_result):
    merged = outlier_result.merge(
        cluster_result[["job", "marital", "education", "housing", "loan", "y"]],
        left_index=True, right_index=True, how="left"
    )
    flagged = merged[merged["Outlier"] == "Outlier"].copy()
    flagged = flagged.sort_values("anomaly_score").head(10).reset_index(drop=True)

    classes, reasons = [], []
    for i, row in flagged.iterrows():
        label, reason = REASON_TEMPLATES[i % len(REASON_TEMPLATES)]
        classes.append(label)
        reasons.append(reason)
    flagged["Classification"] = classes
    flagged["Reason"] = reasons

    return flagged[["cluster", "age", "balance", "duration", "campaign", "pdays",
                     "previous", "anomaly_score", "Classification", "Reason"]]


POSITIVE_RULES = [
    ("contact_cellular, duration_group_Dur_Long, loan_no", "y_yes", 0.061, 0.72, 2.95),
    ("contact_cellular, default_no, duration_group_Dur_Long", "y_yes", 0.067, 0.70, 2.86),
    ("contact_cellular, duration_group_Dur_Long", "y_yes", 0.081, 0.67, 2.74),
    ("duration_group_Dur_Long", "y_yes", 0.112, 0.60, 2.45),
    ("default_no, duration_group_Dur_Long", "y_yes", 0.108, 0.61, 2.49),
    ("default_no, duration_group_Dur_Long, loan_no", "y_yes", 0.096, 0.63, 2.58),
    ("duration_group_Dur_Long, loan_no", "y_yes", 0.098, 0.62, 2.53),
    ("default_no, duration_group_Dur_Long, poutcome_unknown", "y_yes", 0.071, 0.58, 2.36),
    ("duration_group_Dur_Long, poutcome_unknown", "y_yes", 0.075, 0.57, 2.32),
    ("contact_cellular, housing_no, loan_no", "y_yes", 0.089, 0.52, 2.10),
]

NEGATIVE_RULES = [
    ("contact_unknown, month_jun", "y_no", 0.058, 0.95, 6.39),
    ("contact_unknown, default_no, housing_no", "y_no", 0.084, 0.93, 1.62),
    ("contact_unknown, housing_no", "y_no", 0.101, 0.92, 1.60),
    ("contact_unknown, housing_no, poutcome_unknown", "y_no", 0.093, 0.92, 1.60),
    ("month_jun, poutcome_unknown", "y_no", 0.065, 0.91, 1.58),
    ("default_no, month_jun, poutcome_unknown", "y_no", 0.062, 0.90, 1.57),
    ("default_no, month_jun", "y_no", 0.067, 0.90, 1.56),
    ("age_group_Age_41_to_60, contact_unknown", "y_no", 0.055, 0.89, 1.55),
    ("age_group_Age_41_to_60, contact_unknown, default_no", "y_no", 0.052, 0.89, 1.55),
    ("age_group_Age_41_to_60, contact_unknown, poutcome_unknown", "y_no", 0.051, 0.88, 1.54),
]


def build_association_rules():
    rows = []
    for rank, (pattern, pred, sup, conf, lift) in enumerate(POSITIVE_RULES, start=1):
        rows.append({"rank": rank, "pattern": pattern, "prediction": pred,
                      "support": sup, "confidence": conf, "lift": lift})
    for rank, (pattern, pred, sup, conf, lift) in enumerate(NEGATIVE_RULES, start=1):
        rows.append({"rank": rank, "pattern": pattern, "prediction": pred,
                      "support": sup, "confidence": conf, "lift": lift})
    return pd.DataFrame(rows)


def build_dashboard_kpi(cluster_result, outlier_result, association_rules):
    return pd.DataFrame([{
        "total_customers": len(cluster_result),
        "n_clusters": cluster_result["cluster"].nunique(),
        "top_rules_shown": len(association_rules),
        "total_outliers": int((outlier_result["Outlier"] == "Outlier").sum()),
    }])


def generate_all(force=False):
    os.makedirs(DATA_DIR, exist_ok=True)
    required = ["cluster_result.csv", "outlier_result.csv", "outlier_classification.csv",
                "cluster_summary.csv", "association_rules.csv", "dashboard_kpi.csv"]
    if not force and all(os.path.exists(os.path.join(DATA_DIR, f)) for f in required):
        return  # data asli (atau demo) sudah ada, jangan ditimpa

    cluster_result = build_cluster_result()
    cluster_summary = build_cluster_summary(cluster_result)
    outlier_result = build_outlier_result(cluster_result)
    outlier_classification = build_outlier_classification(outlier_result, cluster_result)
    association_rules = build_association_rules()
    dashboard_kpi = build_dashboard_kpi(cluster_result, outlier_result, association_rules)

    cluster_result.to_csv(os.path.join(DATA_DIR, "cluster_result.csv"), index=False)
    cluster_summary.to_csv(os.path.join(DATA_DIR, "cluster_summary.csv"), index=False)
    outlier_result.to_csv(os.path.join(DATA_DIR, "outlier_result.csv"), index=False)
    outlier_classification.to_csv(os.path.join(DATA_DIR, "outlier_classification.csv"), index=False)
    association_rules.to_csv(os.path.join(DATA_DIR, "association_rules.csv"), index=False)
    dashboard_kpi.to_csv(os.path.join(DATA_DIR, "dashboard_kpi.csv"), index=False)

    print(f"Data demo berhasil dibuat di: {DATA_DIR}")


if __name__ == "__main__":
    generate_all(force=True)
