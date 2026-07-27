"""
elasticsearch_store.py — Penyimpanan & query data lewat Elasticsearch (opsional).

Alasan opsional (bukan default): menjalankan Elasticsearch butuh server Java
terpisah yang harus di-deploy sendiri (lihat docker-compose.yml di folder
ini). Supaya dashboard tetap bisa langsung dijalankan tanpa setup tambahan,
app.py & data_prep.py TETAP membaca CSV secara default. Modul ini dipakai
kalau kalian mau mendemonstrasikan "pakai Elasticsearch buat nyimpen csv"
sesuai masukan salah satu kelompok.

Cara pakai:
  1. docker compose up -d           # jalankan ES lokal di localhost:9200
  2. pip install elasticsearch
  3. python elasticsearch_store.py --ingest     # index 6 csv ke ES
  4. Set environment variable USE_ELASTICSEARCH=true sebelum `python app.py`
     -> data_prep.py otomatis query dari ES, bukan dari csv lagi.
"""
import argparse
import os

import pandas as pd

ES_URL = os.environ.get("ES_URL", "http://localhost:9200")
INDEX_PREFIX = "bank-marketing"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

FILES = ["cluster_result", "cluster_summary", "outlier_result",
          "outlier_classification", "association_rules", "dashboard_kpi"]


def get_client():
    from elasticsearch import Elasticsearch
    return Elasticsearch(ES_URL)


def ingest_all(chunk_size=2000):
    """Index keenam CSV ke Elasticsearch, satu index per file:
    bank-marketing-cluster_result, bank-marketing-cluster_summary, dst."""
    from elasticsearch.helpers import bulk

    es = get_client()
    if not es.ping():
        raise ConnectionError(
            f"Tidak bisa konek ke Elasticsearch di {ES_URL}. "
            "Jalankan `docker compose up -d` dulu di folder ini."
        )

    for name in FILES:
        path = os.path.join(DATA_DIR, f"{name}.csv")
        if not os.path.exists(path):
            print(f"[skip] {name}.csv tidak ditemukan")
            continue
        df = pd.read_csv(path)
        index_name = f"{INDEX_PREFIX}-{name}"
        es.indices.delete(index=index_name, ignore_unavailable=True)

        def gen_actions():
            for i, row in df.iterrows():
                yield {"_index": index_name, "_id": i, "_source": row.to_dict()}

        success, errors = bulk(es, gen_actions(), chunk_size=chunk_size, stats_only=True)
        print(f"[ok] {index_name}: {success} dokumen di-index ({errors} error)")


def query_index(name, query=None, size=10000):
    """Ambil dokumen dari index sebagai pandas DataFrame. query=None -> ambil semua."""
    es = get_client()
    body = {"query": query or {"match_all": {}}}
    resp = es.search(index=f"{INDEX_PREFIX}-{name}", body=body, size=size)
    rows = [hit["_source"] for hit in resp["hits"]["hits"]]
    return pd.DataFrame(rows)


def is_available():
    """Dipakai data_prep.py untuk cek apakah harus pakai ES atau fallback csv."""
    try:
        es = get_client()
        return es.ping()
    except Exception:
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest", action="store_true", help="Index semua CSV ke Elasticsearch")
    parser.add_argument("--test-query", metavar="INDEX_NAME", help="Coba query 1 index, contoh: cluster_result")
    args = parser.parse_args()

    if args.ingest:
        ingest_all()
    elif args.test_query:
        df = query_index(args.test_query, size=5)
        print(df)
    else:
        parser.print_help()
