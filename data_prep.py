"""
data_prep.py — Loading, merging, dan feature engineering untuk dashboard v2.

Perubahan penting dari v1:
- job/marital/education/housing/loan/y digabung ke outlier_result (join by
  posisi baris, divalidasi 100% konsisten dengan cluster_result) supaya
  anomaly page juga bisa difilter berdasarkan atribut nasabah.
- age_group/balance_group/duration_group direplikasi persis seperti notebook
  (Phase 3) supaya bisa dipakai untuk live re-mining association rules pada
  data yang sudah difilter user.
- Setiap baris di outlier_result diberi label tipe anomali (Global/Point vs
  Kontekstual) dan daftar fitur yang memicu flag-nya.
"""
import os

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
NUMERIC_COLS = ["age", "balance", "duration", "campaign", "pdays", "previous"]

REQUIRED_FILES = [
    "cluster_result.csv", "cluster_summary.csv", "outlier_result.csv",
    "outlier_classification.csv", "association_rules.csv", "dashboard_kpi.csv",
]


def _load_source():
    """Baca 6 tabel dari Elasticsearch kalau USE_ELASTICSEARCH=true dan server-nya
    hidup; kalau tidak, otomatis fallback ke CSV lokal (default, tidak perlu
    setup apa pun)."""
    use_es = os.environ.get("USE_ELASTICSEARCH", "false").lower() == "true"
    if use_es:
        try:
            import elasticsearch_store as es_store
            if es_store.is_available():
                print("[data_prep] Membaca data dari Elasticsearch ...")
                return {name: es_store.query_index(name) for name in [
                    "cluster_result", "cluster_summary", "outlier_result",
                    "outlier_classification", "association_rules", "dashboard_kpi",
                ]}
            print("[data_prep] USE_ELASTICSEARCH=true tapi server tidak terjangkau, fallback ke CSV.")
        except Exception as e:
            print(f"[data_prep] Gagal baca dari Elasticsearch ({e}), fallback ke CSV.")

    missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(DATA_DIR, f))]
    if missing:
        raise FileNotFoundError("File data belum lengkap di folder data/: " + ", ".join(missing))
    return {name: pd.read_csv(os.path.join(DATA_DIR, f"{name}.csv")) for name in [
        "cluster_result", "cluster_summary", "outlier_result",
        "outlier_classification", "association_rules", "dashboard_kpi",
    ]}


_tables = _load_source()
cluster_result = _tables["cluster_result"]
cluster_summary = _tables["cluster_summary"]
outlier_result = _tables["outlier_result"]
outlier_classification = _tables["outlier_classification"]
association_rules = _tables["association_rules"]
dashboard_kpi = _tables["dashboard_kpi"].iloc[0]

HAS_TEMPORAL = "month" in cluster_result.columns  # sekarang True -- kolom month sudah di-export

DEFAULT_CLUSTER_NAMES = {
    0: "New / Cold Customers",
    1: "High-Value, Previously Successful Customers",
    2: "Housing-Loan Dominant",
    3: "Highly Engaged Long-Term Customers",
}
if "cluster_name" not in cluster_summary.columns:
    cluster_summary["cluster_name"] = cluster_summary["cluster"].map(DEFAULT_CLUSTER_NAMES).fillna(
        "Cluster " + cluster_summary["cluster"].astype(str)
    )
CLUSTER_NAME_MAP = dict(zip(cluster_summary["cluster"], cluster_summary["cluster_name"]))
cluster_result["cluster_name"] = cluster_result["cluster"].map(CLUSTER_NAME_MAP)

CLUSTER_COLORS = {0: "#5B8FF9", 1: "#F6BD16", 2: "#5AD8A6", 3: "#E8684A"}

# ----------------------------------------------------------------------------
# outlier_result.csv sekarang SUDAH punya job/marital/education/housing/loan/y
# secara native (hasil update export notebook) -- tidak perlu lagi trik gabung
# manual berdasarkan posisi baris seperti versi sebelumnya.
# ----------------------------------------------------------------------------
_join_cols = [c for c in ["job", "marital", "education", "housing", "loan", "y"] if c in cluster_result.columns]
missing_join_cols = [c for c in _join_cols if c not in outlier_result.columns]
if missing_join_cols:
    # fallback utk kompatibilitas mundur kalau ada yg masih pakai csv versi lama
    if len(outlier_result) == len(cluster_result) and (outlier_result["age"].values == cluster_result["age"].values).all():
        outlier_result = pd.concat(
            [outlier_result.reset_index(drop=True), cluster_result[missing_join_cols].reset_index(drop=True)], axis=1
        )
outlier_result["cluster_name"] = outlier_result["cluster"].map(CLUSTER_NAME_MAP)

MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
MONTH_LABEL_ID = {"jan": "Januari", "feb": "Februari", "mar": "Maret", "apr": "April", "may": "Mei",
                   "jun": "Juni", "jul": "Juli", "aug": "Agustus", "sep": "September", "oct": "Oktober",
                   "nov": "November", "dec": "Desember"}
CONTACT_OPTIONS = sorted(cluster_result["contact"].dropna().unique()) if "contact" in cluster_result.columns else []
POUTCOME_OPTIONS = sorted(cluster_result["poutcome"].dropna().unique()) if "poutcome" in cluster_result.columns else []


# ----------------------------------------------------------------------------
# Binning persis seperti notebook Phase 3 (dipakai untuk live re-mining & filter)
# ----------------------------------------------------------------------------
def add_business_bins(df):
    df = df.copy()
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 25, 40, 60, 100],
        labels=["Under 25", "25-40", "41-60", "Above 60"], include_lowest=True,
    )
    df["balance_group"] = pd.cut(
        df["balance"], bins=[-np.inf, 0, 500, 2000, np.inf],
        labels=["Negatif/Nol", "Rendah", "Sedang", "Tinggi"],
    )
    df["duration_group"] = pd.cut(
        df["duration"], bins=[0, 60, 180, 300, np.inf],
        labels=["Sangat Singkat", "Singkat", "Sedang", "Panjang"],
    )
    return df


cluster_result = add_business_bins(cluster_result)
outlier_result = add_business_bins(outlier_result)


# ----------------------------------------------------------------------------
# Klasifikasi tipe anomali (Global/Point vs Kontekstual) + fitur pemicu.
# Global/Point  : nilainya sendiri sudah ekstrem dibanding SELURUH populasi (lolos cek IQR per kolom)
# Kontekstual   : tidak ekstrem di satu kolom pun, tapi KOMBINASI kolomnya tidak wajar
#                 (baru terdeteksi Isolation Forest karena melihat semua kolom sekaligus)
# ----------------------------------------------------------------------------
def _compute_anomaly_types(df):
    df = df.copy()
    bounds = {}
    flag_matrix = pd.DataFrame(index=df.index)
    for c in NUMERIC_COLS:
        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        bounds[c] = (lo, hi)
        flag_matrix[c] = (df[c] < lo) | (df[c] > hi)  # vectorized, cepat

    df["is_point_outlier"] = flag_matrix.any(axis=1)

    df["anomaly_type"] = np.where(
        df["Outlier"] != "Outlier", "Normal",
        np.where(df["is_point_outlier"], "Global / Point Anomaly", "Kontekstual (Contextual)")
    )

    # operasi mahal (list building & z-score per baris) HANYA pada baris
    # outlier (~2.261 baris), bukan seluruh 45.211 baris -> jauh lebih cepat
    df["triggered_features"] = [[] for _ in range(len(df))]
    df["flag_reason"] = "-"

    outlier_idx = df.index[df["Outlier"] == "Outlier"]
    if len(outlier_idx):
        sub_flags = flag_matrix.loc[outlier_idx]
        triggered_list = sub_flags.apply(lambda row: [c for c in NUMERIC_COLS if row[c]], axis=1)
        df.loc[outlier_idx, "triggered_features"] = triggered_list.values

        cluster_stats = df.groupby("cluster")[NUMERIC_COLS].agg(["mean", "std"])
        sub = df.loc[outlier_idx]

        def top_contributor(row):
            if row["triggered_features"]:
                return ", ".join(row["triggered_features"])
            cid = row["cluster"]
            best_col, best_z = None, 0
            for c in NUMERIC_COLS:
                mean = cluster_stats.loc[cid, (c, "mean")]
                std = cluster_stats.loc[cid, (c, "std")] or 1e-9
                z = abs((row[c] - mean) / std)
                if z > best_z:
                    best_z, best_col = z, c
            return f"{best_col} (tidak biasa untuk segmennya)" if best_col else "-"

        df.loc[outlier_idx, "flag_reason"] = sub.apply(top_contributor, axis=1)

    return df


outlier_result = _compute_anomaly_types(outlier_result)

FEATURE_LABELS_ID = {
    "age": "Usia", "balance": "Saldo", "duration": "Durasi Percakapan",
    "campaign": "Jumlah Kontak (Kampanye Ini)", "pdays": "Hari Sejak Kontak Terakhir",
    "previous": "Jumlah Kontak Sebelumnya",
}


def classify_with_reason(row):
    """Replikasi persis classify_with_reason di notebook (cell 139) -- dipakai
    live pada baris hasil filter, bukan cuma 10 baris statis dari CSV."""
    if row["balance"] < 0 and row["previous"] >= 10:
        return ("Sinyal Risiko Pemasaran",
                "Saldo negatif tetapi telah dihubungi berkali-kali -- indikasi pemasaran intensif "
                "dengan potensi konversi rendah.")
    if row["balance"] >= 10000:
        return ("Nasabah Bernilai Tinggi",
                "Saldo jauh di atas mayoritas nasabah lain -- kemungkinan nasabah bernilai tinggi "
                "yang sah, bukan kesalahan data.")
    if row["previous"] >= 10:
        return ("Sinyal Risiko Pemasaran",
                f"Telah dihubungi {int(row['previous'])}x sebelumnya -- frekuensi kontak sangat "
                "tinggi, pola pemasaran tidak biasa dan perlu dievaluasi.")
    if row["campaign"] >= 6:
        return ("Sinyal Risiko Pemasaran",
                f"Dihubungi {int(row['campaign'])}x pada kampanye saat ini -- intensitas tinggi, "
                "dapat mengindikasikan strategi kurang efektif.")
    if row["duration"] >= 1000:
        return ("Perlu Investigasi Lanjutan",
                "Durasi percakapan jauh lebih panjang dari mayoritas nasabah -- perilaku tidak umum "
                "yang perlu dianalisis lebih lanjut.")
    return ("Perlu Investigasi Lanjutan",
            "Karakteristik berbeda dari mayoritas populasi, namun belum ada indikator jelas penyebab "
            "utamanya.")


CLASS_BADGE_COLOR = {
    "Sinyal Risiko Pemasaran": "#FDEDEC",
    "Nasabah Bernilai Tinggi": "#EAFAF1",
    "Perlu Investigasi Lanjutan": "#FEF9E7",
}
CLASS_TEXT_COLOR = {
    "Sinyal Risiko Pemasaran": "#C0392B",
    "Nasabah Bernilai Tinggi": "#1E8449",
    "Perlu Investigasi Lanjutan": "#B7950B",
}