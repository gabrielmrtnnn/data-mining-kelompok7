"""
rules_engine.py — Live Apriori mining pada subset data yang sudah difilter
user, plus translasi rule ke bahasa manusia ("Jika ... maka ...").

Ini yang memenuhi permintaan "pipeline supaya gampang scan ulang data sesuai
kebutuhan filter" -- setiap kali filter (age/job/marital/balance/dll) di tab
Association Rules diubah, Apriori benar-benar dijalankan ulang pada subset
data yang sedang aktif, bukan cuma menyaring tabel statis.

Catatan jujur: rule hasil live re-mining ini dibangun dari kolom yang
tersedia di cluster_result.csv (age_group, balance_group, duration_group,
job, marital, education, housing, loan, y). Kolom contact/month/poutcome/
default TIDAK ikut ter-export dari notebook saat ini, sehingga tidak ikut
serta dalam live re-mining -- rule seperti "contact_unknown" pada tabel
Top-20 hasil notebook (Lampiran) hanya muncul di situ, bukan di hasil live
re-mining. Begitu notebook di-export ulang dengan kolom tambahan (lihat
pipeline.py v2), kolom itu otomatis ikut ter-mining di sini.
"""
from mlxtend.frequent_patterns import apriori, association_rules as mine_rules

LIVE_MINING_COLS = ["age_group", "balance_group", "duration_group", "job",
                     "marital", "education", "housing", "loan", "y"]
EXTRA_TEMPORAL_COLS = ["month", "contact", "poutcome", "default"]  # ikut kalau tersedia


def build_transactions(df, has_temporal=False):
    cols = LIVE_MINING_COLS + (EXTRA_TEMPORAL_COLS if has_temporal else [])
    cols = [c for c in cols if c in df.columns]
    sub = df[cols].copy()
    encoded = __import__("pandas").get_dummies(sub, prefix_sep="_")
    return encoded.astype(bool)


def mine_live_rules(df, min_support=0.05, min_lift=1.2, top_n_each=10, has_temporal=False):
    """Jalankan Apriori pada df (hasil filter). Return DataFrame rules atau None kalau data terlalu sedikit."""
    if len(df) < 30:
        return None, "Data terlalu sedikit setelah difilter (<30 baris) untuk mining yang bermakna."

    encoded = build_transactions(df, has_temporal=has_temporal)
    target_cols = [c for c in encoded.columns if c.startswith("y_")]
    if not target_cols:
        return None, "Kolom target (y) tidak ditemukan setelah encoding."

    try:
        itemsets = apriori(encoded, min_support=min_support, use_colnames=True, max_len=4)
    except Exception as e:
        return None, f"Mining gagal: {e}"

    if itemsets.empty:
        return None, "Tidak ada kombinasi yang cukup sering muncul (coba turunkan filter atau perluas rentang)."

    try:
        rules = mine_rules(itemsets, metric="lift", min_threshold=min_lift, num_itemsets=len(itemsets))
    except Exception as e:
        return None, f"Pembentukan rule gagal: {e}"

    if rules.empty:
        return None, "Tidak ditemukan aturan dengan Lift signifikan pada data yang difilter ini."

    out_rows = []
    for target in target_cols:
        filt = rules[rules["consequents"].apply(lambda x: target in x)].copy()
        if filt.empty:
            continue
        filt = filt[filt["antecedents"].apply(lambda x: len(x) <= 3)]
        filt["pattern"] = filt["antecedents"].apply(lambda x: ", ".join(sorted(list(x))))
        filt = filt.drop_duplicates(subset="pattern").sort_values(
            by=["lift", "confidence"], ascending=False
        ).head(top_n_each)
        for _, r in filt.iterrows():
            out_rows.append({
                "pattern": r["pattern"], "prediction": target,
                "support": round(r["support"], 4), "confidence": round(r["confidence"], 4),
                "lift": round(r["lift"], 4),
            })

    if not out_rows:
        return None, "Tidak ada rule yang mengarah ke target y_yes/y_no pada data ini."

    import pandas as pd
    result = pd.DataFrame(out_rows).sort_values(["prediction", "lift"], ascending=[True, False])
    result.insert(0, "rank", result.groupby("prediction").cumcount() + 1)
    return result, None


# ----------------------------------------------------------------------------
# Translasi "Jika ... maka ..." bahasa manusia
# ----------------------------------------------------------------------------
TOKEN_TRANSLATION = {
    "age_group_Under 25": "usia di bawah 25 tahun",
    "age_group_25-40": "usia 25-40 tahun",
    "age_group_41-60": "usia 41-60 tahun",
    "age_group_Above 60": "usia di atas 60 tahun",
    "balance_group_Negatif/Nol": "saldo negatif atau nol",
    "balance_group_Rendah": "saldo rendah",
    "balance_group_Sedang": "saldo sedang",
    "balance_group_Tinggi": "saldo tinggi",
    "duration_group_Sangat Singkat": "percakapan sangat singkat",
    "duration_group_Singkat": "percakapan singkat",
    "duration_group_Sedang": "percakapan sedang",
    "duration_group_Panjang": "percakapan panjang",
    "housing_yes": "punya cicilan rumah",
    "housing_no": "tidak punya cicilan rumah",
    "loan_yes": "punya pinjaman pribadi",
    "loan_no": "tidak punya pinjaman pribadi",
    "y_yes": "SETUJU membuka deposito",
    "y_no": "MENOLAK membuka deposito",
    "default_yes": "punya riwayat kredit macet",
    "default_no": "riwayat kredit baik",
    "contact_cellular": "dihubungi via ponsel",
    "contact_telephone": "dihubungi via telepon rumah",
    "contact_unknown": "info kontak tidak lengkap",
    "poutcome_success": "kampanye sebelumnya berhasil",
    "poutcome_failure": "kampanye sebelumnya gagal",
    "poutcome_unknown": "belum pernah ikut kampanye",
    "poutcome_other": "hasil kampanye sebelumnya lainnya",
}
MONTH_MAP = {"jan": "Januari", "feb": "Februari", "mar": "Maret", "apr": "April",
             "may": "Mei", "jun": "Juni", "jul": "Juli", "aug": "Agustus",
             "sep": "September", "oct": "Oktober", "nov": "November", "dec": "Desember"}
for _m, _name in MONTH_MAP.items():
    TOKEN_TRANSLATION[f"month_{_m}"] = f"dihubungi bulan {_name}"


def translate_token(token):
    if token in TOKEN_TRANSLATION:
        return TOKEN_TRANSLATION[token]
    if token.startswith("job_"):
        return f"pekerjaan {token[4:].replace('-', ' ')}"
    if token.startswith("marital_"):
        return f"status {token[8:]}"
    if token.startswith("education_"):
        return f"pendidikan {token[10:]}"
    return token.replace("_", " ")


def humanize_rule(pattern, prediction):
    """'contact_cellular, duration_group_Panjang' + 'y_yes'
    -> 'Jika nasabah dihubungi via ponsel dan percakapan panjang, maka
        kemungkinan besar nasabah SETUJU membuka deposito.'"""
    tokens = [t.strip() for t in pattern.split(",")]
    parts = [translate_token(t) for t in tokens]
    if len(parts) == 1:
        cond = parts[0]
    elif len(parts) == 2:
        cond = f"{parts[0]} dan {parts[1]}"
    else:
        cond = ", ".join(parts[:-1]) + f", dan {parts[-1]}"
    result = translate_token(prediction)
    verb = "kemungkinan besar nasabah"
    return f"Jika nasabah {cond}, maka {verb} {result}."
