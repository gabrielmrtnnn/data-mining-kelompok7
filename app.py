"""
app.py — Dashboard KDD Bank Marketing (Kelompok 7)
========================================================
Jalankan: pip install -r requirements.txt && python app.py
"""
import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html, ctx
from functools import lru_cache
import textwrap

import data_prep as dp
import rules_engine as re_engine

TEMPLATE = "plotly_white"
CLUSTER_COLORS = dp.CLUSTER_COLORS
CLUSTER_NAME_MAP = dp.CLUSTER_NAME_MAP
NUMERIC_AXES = ["age", "balance", "duration", "campaign", "pdays", "previous"]

# Tema FLATLY dipadukan dengan assets/custom.css (palet navy/steel korporat)
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY],
                 title="Dashboard KDD - Bank Marketing", suppress_callback_exceptions=True)
server = app.server

# ----------------------------------------------------------------------------
# Helper umum
# ----------------------------------------------------------------------------
def section_title(text, subtitle=None):
    children = [html.H4(text, className="section-title mt-3 mb-1")]
    if subtitle:
        children.append(html.P(subtitle, className="text-muted mb-3"))
    return html.Div(children)

def kpi_card(title, value_id, subtitle, color):
    return dbc.Card(
        dbc.CardBody([
            html.Div(title, className="kpi-label mb-1"),
            html.H3(id=value_id, className="kpi-value mb-0", style={"color": color}),
            html.Div(subtitle, className="kpi-sub"),
        ]),
        className="shadow-sm h-100 kpi-card",
    )

def rationale_box(title, text, color="light"):
    return dbc.Alert([html.B(title + ": "), text], color=color, className="border-0 shadow-sm small")

AGE_MIN, AGE_MAX = int(dp.cluster_result["age"].min()), int(dp.cluster_result["age"].max())
BAL_MIN, BAL_MAX = int(dp.cluster_result["balance"].min()), int(dp.cluster_result["balance"].max())
JOB_OPTIONS = sorted(dp.cluster_result["job"].dropna().unique())
MARITAL_OPTIONS = sorted(dp.cluster_result["marital"].dropna().unique())
EDU_OPTIONS = sorted(dp.cluster_result["education"].dropna().unique())
CLUSTER_OPTIONS = sorted(dp.cluster_result["cluster"].unique())

def make_filter_panel(prefix, show_cluster_filter=True):
    cluster_filter = []
    if show_cluster_filter:
        cluster_filter = [
            dbc.Col([
                html.Label("Segmen", className="fw-semibold small"),
                dcc.Dropdown(
                    id=f"{prefix}-f-cluster",
                    options=[{"label": f"Segmen {c} - {CLUSTER_NAME_MAP[c]}", "value": c} for c in CLUSTER_OPTIONS],
                    multi=True, placeholder="Semua segmen",
                ),
            ], md=3),
        ]
    return dbc.Card(
        dbc.CardBody([
            html.Div([
                html.Span("Filter Data", className="filter-panel-title"),
                dbc.Button("Reset Filter", id=f"{prefix}-f-reset", size="sm", color="secondary", outline=True, className="float-end p-1"),
            ], className="mb-3 border-bottom pb-2"),
            dbc.Row([
                dbc.Col([
                    html.Label("Rentang Usia", className="fw-semibold small"),
                    dcc.RangeSlider(id=f"{prefix}-f-age", min=AGE_MIN, max=AGE_MAX,
                                     value=[AGE_MIN, AGE_MAX],
                                     marks={AGE_MIN: str(AGE_MIN), AGE_MAX: str(AGE_MAX)},
                                     tooltip={"placement": "bottom", "always_visible": False}),
                ], md=3),
                dbc.Col([
                    html.Label("Rentang Saldo", className="fw-semibold small"),
                    dcc.RangeSlider(id=f"{prefix}-f-balance", min=BAL_MIN, max=BAL_MAX,
                                     value=[BAL_MIN, BAL_MAX],
                                     marks={BAL_MIN: str(BAL_MIN), BAL_MAX: str(BAL_MAX)},
                                     tooltip={"placement": "bottom", "always_visible": False}),
                ], md=3),
                dbc.Col([
                    html.Label("Pekerjaan", className="fw-semibold small"),
                    dcc.Dropdown(id=f"{prefix}-f-job", options=[{"label": j, "value": j} for j in JOB_OPTIONS],
                                 multi=True, placeholder="Semua pekerjaan"),
                ], md=3),
                *cluster_filter,
            ], className="mb-2 g-2"),
            dbc.Row([
                dbc.Col([
                    html.Label("Status Pernikahan", className="fw-semibold small"),
                    dcc.Dropdown(id=f"{prefix}-f-marital", options=[{"label": m, "value": m} for m in MARITAL_OPTIONS],
                                 multi=True, placeholder="Semua status"),
                ], md=3),
                dbc.Col([
                    html.Label("Pendidikan", className="fw-semibold small"),
                    dcc.Dropdown(id=f"{prefix}-f-education", options=[{"label": e, "value": e} for e in EDU_OPTIONS],
                                 multi=True, placeholder="Semua pendidikan"),
                ], md=3),
                dbc.Col([
                    html.Label("Cicilan Rumah (Housing)", className="fw-semibold small"),
                    dcc.RadioItems(id=f"{prefix}-f-housing",
                                   options=[{"label": " Semua", "value": "all"}, {"label": " Ya", "value": "yes"},
                                            {"label": " Tidak", "value": "no"}],
                                   value="all", inline=True, inputStyle={"marginRight": "4px", "marginLeft": "10px"}),
                ], md=3),
                dbc.Col([
                    html.Label("Pinjaman Pribadi (Loan)", className="fw-semibold small"),
                    dcc.RadioItems(id=f"{prefix}-f-loan",
                                   options=[{"label": " Semua", "value": "all"}, {"label": " Ya", "value": "yes"},
                                            {"label": " Tidak", "value": "no"}],
                                   value="all", inline=True, inputStyle={"marginRight": "4px", "marginLeft": "10px"}),
                ], md=3),
            ], className="g-2"),
            (dbc.Row([
                dbc.Col([
                    html.Label("Bulan Kontak (Waktu)", className="fw-semibold small"),
                    dcc.Dropdown(id=f"{prefix}-f-month",
                                 options=[{"label": dp.MONTH_LABEL_ID[m], "value": m} for m in dp.MONTH_ORDER
                                          if m in dp.cluster_result["month"].unique()],
                                 multi=True, placeholder="Semua bulan"),
                ], md=4),
                dbc.Col([
                    html.Label("Channel Kontak", className="fw-semibold small"),
                    dcc.Dropdown(id=f"{prefix}-f-contact",
                                 options=[{"label": c, "value": c} for c in dp.CONTACT_OPTIONS],
                                 multi=True, placeholder="Semua channel"),
                ], md=4),
                dbc.Col([
                    html.Label("Hasil Kampanye Sebelumnya", className="fw-semibold small"),
                    dcc.Dropdown(id=f"{prefix}-f-poutcome",
                                 options=[{"label": p, "value": p} for p in dp.POUTCOME_OPTIONS],
                                 multi=True, placeholder="Semua hasil"),
                ], md=4),
            ], className="g-2 mt-1") if dp.HAS_TEMPORAL else html.Div([
                dcc.Dropdown(id=f"{prefix}-f-month", style={"display": "none"}),
                dcc.Dropdown(id=f"{prefix}-f-contact", style={"display": "none"}),
                dcc.Dropdown(id=f"{prefix}-f-poutcome", style={"display": "none"}),
            ])),
            html.Div(id=f"{prefix}-f-summary", className="small text-muted mt-3 fst-italic"),
        ]),
        className="shadow-sm mb-4 filter-panel",
    )

def apply_filters(df, age_range, balance_range, jobs, maritals, educations, housing, loan,
                   clusters=None, months=None, contacts=None, poutcomes=None):
    out = df[(df["age"] >= age_range[0]) & (df["age"] <= age_range[1]) &
             (df["balance"] >= balance_range[0]) & (df["balance"] <= balance_range[1])]
    if jobs:
        out = out[out["job"].isin(jobs)]
    if maritals:
        out = out[out["marital"].isin(maritals)]
    if educations:
        out = out[out["education"].isin(educations)]
    if housing and housing != "all":
        out = out[out["housing"] == housing]
    if loan and loan != "all":
        out = out[out["loan"] == loan]
    if clusters:
        out = out[out["cluster"].isin(clusters)]
    if months and "month" in out.columns:
        out = out[out["month"].isin(months)]
    if contacts and "contact" in out.columns:
        out = out[out["contact"].isin(contacts)]
    if poutcomes and "poutcome" in out.columns:
        out = out[out["poutcome"].isin(poutcomes)]
    return out

def filter_summary_text(n_total, n_filtered):
    pct = (n_filtered / n_total * 100) if n_total else 0
    return f"Menampilkan {n_filtered:,} dari {n_total:,} baris data ({pct:.1f}%) sesuai filter aktif."

# ============================================================================
# TAB 0 — EXECUTIVE SUMMARY (statis, tidak bergantung filter -> tanpa callback)
# ============================================================================
kpi = dp.dashboard_kpi
n_anomaly_type = dp.outlier_result["anomaly_type"].value_counts()

SUMMARY_TOTAL = f"{int(kpi['total_customers']):,}"
SUMMARY_NCLUST = str(int(kpi['n_clusters']))
SUMMARY_NRULES = str(int(kpi['top_rules_shown']))
SUMMARY_NANOM = f"{int(kpi['total_outliers']):,}"

SUMMARY_FIG_CLUSTER = px.bar(
    dp.cluster_summary, x="cluster_name", y="pct_subscribed", color="cluster_name",
    text="pct_subscribed", color_discrete_map={dp.CLUSTER_NAME_MAP[c]: CLUSTER_COLORS.get(c) for c in dp.CLUSTER_NAME_MAP},
    title="Tingkat Closing per Segmen (%)", labels={"pct_subscribed": "% Closing", "cluster_name": ""},
)
SUMMARY_FIG_CLUSTER.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
SUMMARY_FIG_CLUSTER.update_layout(template=TEMPLATE, showlegend=False, margin=dict(t=50, b=10, l=10, r=10))

_top_rules = dp.association_rules.sort_values("lift", ascending=False).head(6).sort_values("lift").copy()
_top_rules["full_sentence"] = _top_rules.apply(
    lambda r: re_engine.humanize_rule(r["pattern"], r["prediction"]), axis=1
)

_top_rules["label"] = _top_rules["full_sentence"].apply(
    lambda s: "<br>".join(textwrap.wrap(s, width=50))
)
SUMMARY_FIG_RULES = px.bar(
    _top_rules, x="lift", y="label", orientation="h", color="prediction",
    color_discrete_map={"y_yes": "#16A085", "y_no": "#E8684A"},
    title="6 Pola Paling Kuat (berdasarkan Lift)", labels={"lift": "Lift", "label": ""},
    hover_data={"full_sentence": True, "label": False},
)
SUMMARY_FIG_RULES.update_layout(
    template=TEMPLATE, margin=dict(t=50, b=10, l=10, r=10), legend_title="",
    yaxis=dict(automargin=True, tickfont=dict(size=11)),
    height=480,
)

tab_summary = dbc.Container([
    section_title("Ringkasan Eksekutif"),
    dbc.Alert([
        html.B("Insight Utama: "),
        "Kualitas komunikasi merupakan faktor penentu keberhasilan kampanye dibandingkan profil demografis nasabah. Sebagian besar kasus anomali dalam data merupakan sinyal bisnis strategis (seperti aktivitas over-contacting atau nasabah bernilai tinggi), bukan sekadar kesalahan pencatatan data.",
    ], color="info", className="border-0 shadow-sm"),
    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody([
            html.Div("Total Nasabah", className="kpi-label mb-1"),
            html.H3(SUMMARY_TOTAL, className="kpi-value mb-0", style={"color": "#2c3e50"}),
            html.Div("Baris data dianalisis", className="kpi-sub"),
        ]), className="shadow-sm h-100 kpi-card"), md=3, className="mb-3"),
        dbc.Col(dbc.Card(dbc.CardBody([
            html.Div("Jumlah Segmen", className="kpi-label mb-1"),
            html.H3(SUMMARY_NCLUST, className="kpi-value mb-0", style={"color": "#2980b9"}),
            html.Div("Profil nasabah teridentifikasi", className="kpi-sub"),
        ]), className="shadow-sm h-100 kpi-card"), md=3, className="mb-3"),
        dbc.Col(dbc.Card(dbc.CardBody([
            html.Div("Association Rules", className="kpi-label mb-1"),
            html.H3(SUMMARY_NRULES, className="kpi-value mb-0", style={"color": "#27ae60"}),
            html.Div("Pola perilaku ditemukan", className="kpi-sub"),
        ]), className="shadow-sm h-100 kpi-card"), md=3, className="mb-3"),
        dbc.Col(dbc.Card(dbc.CardBody([
            html.Div("Deteksi Anomali", className="kpi-label mb-1"),
            html.H3(SUMMARY_NANOM, className="kpi-value mb-0", style={"color": "#c0392b"}),
            html.Div("Kasus untuk diinvestigasi", className="kpi-sub"),
        ]), className="shadow-sm h-100 kpi-card"), md=3, className="mb-3"),
    ]),
    dbc.Row([
        dbc.Col(dcc.Graph(figure=SUMMARY_FIG_CLUSTER, config={"displayModeBar": False}), md=6),
        dbc.Col(dcc.Graph(figure=SUMMARY_FIG_RULES, config={"displayModeBar": False}), md=6),
    ], className="mb-4"),
    section_title("Sorotan Analisis"),
    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody([
            html.H6("1. Segmentasi Optimal", className="fw-bold text-primary"),
            html.P("Meskipun mewakili hanya 0,4% dari populasi, terdapat satu segmen spesifik yang menghasilkan tingkat closing tertinggi hingga 43,1%.", className="small mb-0"),
        ]), className="shadow-sm h-100"), md=4, className="mb-3"),
        dbc.Col(dbc.Card(dbc.CardBody([
            html.H6("2. Pengaruh Komunikasi", className="fw-bold text-success"),
            html.P("Kontak melalui ponsel yang menghasilkan percakapan panjang terbukti ≈3x lebih efektif. Sebaliknya, informasi kontak tidak lengkap memiliki risiko penolakan ≈6x lipat.", className="small mb-0"),
        ]), className="shadow-sm h-100"), md=4, className="mb-3"),
        dbc.Col(dbc.Card(dbc.CardBody([
            html.H6("3. Peluang dari Anomali", className="fw-bold text-danger"),
            html.P("70% anomali terdeteksi merupakan kasus over-contacting yang memerlukan batasan operasional, sedangkan 20% sisanya adalah nasabah bernilai tinggi.", className="small mb-0"),
        ]), className="shadow-sm h-100"), md=4, className="mb-3"),
    ]),
], fluid=True)

# ============================================================================
# TAB 1 — SEGMENTASI
# ============================================================================
tab_segmentation = dbc.Container([
    section_title("Segmentasi Nasabah",
                   "Analisis segmentasi ini menggunakan K-Means (K=4) untuk membagi nasabah ke dalam kelompok dengan karakteristik finansial dan profil yang seragam."),
    make_filter_panel("seg", show_cluster_filter=True),
    dbc.Row([
        dbc.Col(kpi_card("Nasabah Terfilter", "seg-kpi-n", "Dari total populasi", "#2c3e50"), md=3, className="mb-3"),
        dbc.Col(kpi_card("Rata-rata Closing", "seg-kpi-conv", "Pada filter aktif", "#27ae60"), md=3, className="mb-3"),
        dbc.Col(kpi_card("Segmen Dominan", "seg-kpi-dom", "Mayoritas profil saat ini", "#2980b9"), md=3, className="mb-3"),
        dbc.Col(kpi_card("Konversi Tertinggi", "seg-kpi-best", "Segmen paling responsif", "#8e44ad"), md=3, className="mb-3"),
    ]),
    dbc.Row([
        dbc.Col([
            html.Label("Sumbu X", className="fw-semibold small"),
            dcc.Dropdown(id="seg-scatter-x", options=[{"label": c, "value": c} for c in NUMERIC_AXES], value="age", clearable=False),
        ], md=3),
        dbc.Col([
            html.Label("Sumbu Y", className="fw-semibold small"),
            dcc.Dropdown(id="seg-scatter-y", options=[{"label": c, "value": c} for c in NUMERIC_AXES], value="balance", clearable=False),
        ], md=3),
    ], className="mb-2 g-2"),
    dcc.Graph(id="seg-scatter", config={"displayModeBar": True}, style={"height": "560px"}),
    html.Div(className="mb-4"),
    section_title("Distribusi Segmen"),
    dcc.Graph(id="seg-pie", config={"displayModeBar": False}),
    html.Div(className="mb-3"),
    section_title("Karakteristik per Segmen",
                   "Rata-rata nilai fitur untuk setiap kelompok, diukur dalam skala metrik aslinya masing-masing."),
    dcc.Graph(id="seg-small-multiples", config={"displayModeBar": False}, style={"height": "620px"}),
    html.Div(id="seg-profile-cards"),
], fluid=True)

def _seg_filtered(age, balance, jobs, maritals, edus, housing, loan, clusters, months=None, contacts=None, poutcomes=None):
    return apply_filters(dp.cluster_result, age, balance, jobs, maritals, edus, housing, loan, clusters,
                          months, contacts, poutcomes)

def _hkey(*args):
    """Ubah argumen filter (list -> tuple) jadi hashable, supaya bisa dipakai
    sebagai cache key oleh lru_cache -- Dash Input list values aslinya
    unhashable jadi tidak bisa langsung di-cache."""
    return tuple(tuple(a) if isinstance(a, list) else a for a in args)

@lru_cache(maxsize=256)
def _segmentation_core(key):
    age, balance, jobs, maritals, edus, housing, loan, clusters, months, contacts, poutcomes = key
    df = _seg_filtered(list(age), list(balance), jobs, maritals, edus, housing, loan, clusters, months, contacts, poutcomes)
    n = len(df)
    if n == 0:
        empty_fig = go.Figure().update_layout(template=TEMPLATE, annotations=[dict(text="Tidak ada data pada filter ini", showarrow=False)])
        return "0", "-", "-", "-", empty_fig, empty_fig, html.Div("Tidak ada data."), filter_summary_text(len(dp.cluster_result), 0)
    return _build_segmentation_outputs(df, n)

@app.callback(
    [Output("seg-kpi-n", "children"), Output("seg-kpi-conv", "children"),
     Output("seg-kpi-dom", "children"), Output("seg-kpi-best", "children"),
     Output("seg-pie", "figure"), Output("seg-small-multiples", "figure"),
     Output("seg-profile-cards", "children"), Output("seg-f-summary", "children")],
    [Input("seg-f-age", "value"), Input("seg-f-balance", "value"), Input("seg-f-job", "value"),
     Input("seg-f-marital", "value"), Input("seg-f-education", "value"),
     Input("seg-f-housing", "value"), Input("seg-f-loan", "value"), Input("seg-f-cluster", "value"),
     Input("seg-f-month", "value"), Input("seg-f-contact", "value"), Input("seg-f-poutcome", "value")],
)
def update_segmentation(age, balance, jobs, maritals, edus, housing, loan, clusters, months, contacts, poutcomes):
    key = _hkey(age, balance, jobs, maritals, edus, housing, loan, clusters, months, contacts, poutcomes)
    return _segmentation_core(key)

def _build_segmentation_outputs(df, n):
    conv = (df["y"] == "yes").mean() * 100
    counts = df["cluster_name"].value_counts()
    dominant = counts.idxmax() if len(counts) else "-"

    grp = df.groupby("cluster_name").agg(size=("cluster", "count"), conv=("y", lambda x: (x == "yes").mean() * 100))
    best = grp["conv"].idxmax() if len(grp) else "-"

    fig_pie = px.pie(counts.reset_index(), names="cluster_name", values="count", hole=0.45,
                      color="cluster_name",
                      color_discrete_map={CLUSTER_NAME_MAP[c]: CLUSTER_COLORS.get(c) for c in CLUSTER_NAME_MAP},
                      title="Proporsi Segmen")
    fig_pie.update_traces(textinfo="percent+label", hovertemplate="%{label}<br>%{value:,} nasabah<extra></extra>")
    fig_pie.update_layout(template=TEMPLATE, showlegend=False, margin=dict(t=50, b=10, l=10, r=10))

    from plotly.subplots import make_subplots
    fig_sm = make_subplots(rows=2, cols=3, subplot_titles=[f.capitalize() for f in NUMERIC_AXES])
    for i, feat in enumerate(NUMERIC_AXES):
        r, c = i // 3 + 1, i % 3 + 1
        agg = df.groupby("cluster_name")[feat].mean().reindex(
            [CLUSTER_NAME_MAP[cc] for cc in sorted(CLUSTER_NAME_MAP) if CLUSTER_NAME_MAP[cc] in df["cluster_name"].unique()]
        )
        colors = [CLUSTER_COLORS.get(cc) for cc in sorted(CLUSTER_NAME_MAP) if CLUSTER_NAME_MAP[cc] in agg.index]
        fig_sm.add_trace(
            go.Bar(x=agg.index, y=agg.values, marker_color=colors, showlegend=False,
                   hovertemplate="%{x}<br>Rata-rata: %{y:.1f}<extra></extra>"),
            row=r, col=c,
        )
    fig_sm.update_layout(template=TEMPLATE, title_text="Rata-rata Fitur per Segmen",
                          margin=dict(t=60, b=10, l=10, r=10))
    fig_sm.update_xaxes(tickfont=dict(size=8))

    cards = []
    for cname in counts.index:
        cid = [c for c, n_ in CLUSTER_NAME_MAP.items() if n_ == cname][0]
        row = grp.loc[cname]
        cards.append(dbc.Col(dbc.Card([
            dbc.CardHeader(html.B(f"{cname}"), style={"backgroundColor": CLUSTER_COLORS.get(cid), "color": "white"}),
            dbc.CardBody([
                html.Span(f"{int(row['size']):,} nasabah pada filter ini", className="badge bg-secondary me-1"),
                html.Span(f"{row['conv']:.1f}% closing", className="badge bg-success"),
            ]),
        ], className="shadow-sm h-100"), md=3, className="mb-3"))

    return (f"{n:,}", f"{conv:.1f}%", dominant, best, fig_pie, fig_sm, dbc.Row(cards),
            filter_summary_text(len(dp.cluster_result), n))

@app.callback(
    Output("seg-scatter", "figure"),
    [Input("seg-scatter-x", "value"), Input("seg-scatter-y", "value"),
     Input("seg-f-age", "value"), Input("seg-f-balance", "value"), Input("seg-f-job", "value"),
     Input("seg-f-marital", "value"), Input("seg-f-education", "value"),
     Input("seg-f-housing", "value"), Input("seg-f-loan", "value"), Input("seg-f-cluster", "value"),
     Input("seg-f-month", "value"), Input("seg-f-contact", "value"), Input("seg-f-poutcome", "value")],
)
def update_seg_scatter(x, y, age, balance, jobs, maritals, edus, housing, loan, clusters, months, contacts, poutcomes):
    df = _seg_filtered(age, balance, jobs, maritals, edus, housing, loan, clusters, months, contacts, poutcomes)
    sample = df.sample(min(4000, len(df)), random_state=1) if len(df) else df
    fig = px.scatter(
        sample, x=x, y=y, color="cluster_name",
        color_discrete_map={CLUSTER_NAME_MAP[c]: CLUSTER_COLORS.get(c) for c in CLUSTER_NAME_MAP},
        opacity=0.55, title=f"Peta Segmentasi Nasabah: {x} vs {y}",
        labels={"cluster_name": "Segmen"},
        hover_data={"job": True, "marital": True, "y": True},
    )
    fig.update_layout(template=TEMPLATE, margin=dict(t=50, b=10, l=10, r=10), legend=dict(orientation="h", y=-0.12))
    return fig

@app.callback(
    [Output(f"seg-f-age", "value"), Output(f"seg-f-balance", "value"), Output(f"seg-f-job", "value"),
     Output(f"seg-f-marital", "value"), Output(f"seg-f-education", "value"),
     Output(f"seg-f-housing", "value"), Output(f"seg-f-loan", "value"), Output(f"seg-f-cluster", "value"),
     Output(f"seg-f-month", "value"), Output(f"seg-f-contact", "value"), Output(f"seg-f-poutcome", "value")],
    Input("seg-f-reset", "n_clicks"), prevent_initial_call=True,
)
def reset_seg_filters(_):
    return [AGE_MIN, AGE_MAX], [BAL_MIN, BAL_MAX], None, None, None, "all", "all", None, None, None, None

# ============================================================================
# TAB 2 — ASSOCIATION RULES
# ============================================================================
RULE_RECOMMENDATION_KEYWORDS = [
    ("duration_group_Panjang", "Fokuskan interaksi untuk menjaga durasi percakapan sebelum menyimpulkan panggilan."),
    ("contact_cellular", "Jadikan nomor seluler sebagai prioritas saluran komunikasi utama."),
    ("contact_unknown", "Identifikasi dan lengkapi profil kontak sebelum memulai *campaign* berikutnya."),
    ("housing_no", "Nasabah tanpa cicilan properti cenderung lebih likuid; siapkan penawaran khusus."),
    ("loan_no", "Ketiadaan pinjaman personal mencerminkan kesiapan finansial untuk investasi baru."),
    ("month_jun", "Lakukan tinjauan khusus terhadap strategi pemasaran yang dieksekusi pada bulan Juni."),
    ("poutcome_success", "Maksimalkan upaya retensi dan penawaran ulang pada kelompok ini."),
    ("age_group_41-60", "Sesuaikan materi promosi untuk relevansi maksimal dengan demografi usia mapan."),
]

def generate_recommendation(pattern, prediction):
    matches = [rec for key, rec in RULE_RECOMMENDATION_KEYWORDS if key in pattern]
    if not matches:
        return ("Manfaatkan kombinasi faktor ini sebagai acuan segmentasi *lead* pada kampanye masa depan."
                if prediction == "y_yes" else
                "Lakukan penyesuaian strategi komunikasi atau kurangi prioritas kontak untuk profil ini.")
    return " ".join(matches[:2])

tab_rules = dbc.Container([
    section_title("Association Rule Mining (Live Apriori)",
                   "Model akan secara dinamis mencari pola asosiatif terbaru berdasarkan penyesuaian filter data di bawah ini."),
    make_filter_panel("rul", show_cluster_filter=True),
    dbc.Row([
        dbc.Col([
            html.Label("Ambang Minimum Support", className="fw-semibold small"),
            dcc.Slider(id="rul-min-support", min=0.02, max=0.15, step=0.01, value=0.05,
                       marks={0.02: "0.02", 0.05: "0.05", 0.1: "0.10", 0.15: "0.15"},
                       tooltip={"placement": "bottom"}),
        ], md=4),
        dbc.Col([
            html.Label("Ambang Minimum Lift", className="fw-semibold small"),
            dcc.Slider(id="rul-min-lift", min=1.0, max=3.0, step=0.1, value=1.2,
                       marks={1.0: "1.0", 1.5: "1.5", 2.0: "2.0", 3.0: "3.0"},
                       tooltip={"placement": "bottom"}),
        ], md=4),
        dbc.Col([
            html.Label("Batas Tampilan Aturan", className="fw-semibold small"),
            dcc.RadioItems(id="rul-topn", options=[{"label": " Top 10", "value": 10}, {"label": " Semua", "value": 50}],
                           value=10, inline=True, inputStyle={"marginRight": "4px", "marginLeft": "10px"}),
        ], md=4),
    ], className="mb-3 g-2"),
    dcc.Loading(html.Div(id="rul-status")),
    dbc.Row([
        dbc.Col([
            html.H5("Pendorong Nasabah Setuju", className="text-success fw-bold"),
            html.Div(id="rul-cards-yes"),
        ], md=6),
        dbc.Col([
            html.H5("Pendorong Nasabah Menolak", className="text-danger fw-bold"),
            html.Div(id="rul-cards-no"),
        ], md=6),
    ]),
    dcc.Graph(id="rul-chart", config={"displayModeBar": False}, className="mt-4"),
], fluid=True)

def _rule_card(row):
    sentence = re_engine.humanize_rule(row["pattern"], row["prediction"])
    rec = generate_recommendation(row["pattern"], row["prediction"])
    is_positive = row["prediction"] == "y_yes"
    card_class = "rule-card-positive" if is_positive else "rule-card-negative"
    badge_class = "badge-positive" if is_positive else "badge-negative"
    return dbc.Card(dbc.CardBody([
        html.P(sentence, className="mb-2 fw-semibold", style={"whiteSpace": "normal", "wordBreak": "break-word"}),
        html.Div([
            html.Span(f"Probabilitas {row['lift']:.1f}x", className=f"badge {badge_class} me-2"),
            html.Span(f"Support {row['support']:.2f}", className="badge badge-neutral me-2"),
            html.Span(f"Confidence {row['confidence']:.2f}", className="badge badge-neutral"),
        ], className="mb-3"),
        html.P([html.B("Rekomendasi Strategis: "), rec], className="small text-muted mb-1",
               style={"whiteSpace": "normal", "wordBreak": "break-word"}),
        html.P(f"Kombinasi Teknis: {row['pattern']} → {row['prediction']}", className="small text-black-50 mb-0",
               style={"whiteSpace": "normal", "wordBreak": "break-word", "fontSize": "0.75rem"}),
    ]), className=f"shadow-sm mb-3 {card_class}")

@app.callback(
    [Output("rul-cards-yes", "children"), Output("rul-cards-no", "children"),
     Output("rul-chart", "figure"), Output("rul-status", "children"), Output("rul-f-summary", "children")],
    [Input("rul-f-age", "value"), Input("rul-f-balance", "value"), Input("rul-f-job", "value"),
     Input("rul-f-marital", "value"), Input("rul-f-education", "value"),
     Input("rul-f-housing", "value"), Input("rul-f-loan", "value"), Input("rul-f-cluster", "value"),
     Input("rul-f-month", "value"), Input("rul-f-contact", "value"), Input("rul-f-poutcome", "value"),
     Input("rul-min-support", "value"), Input("rul-min-lift", "value"), Input("rul-topn", "value")],
)
def update_rules(age, balance, jobs, maritals, edus, housing, loan, clusters, months, contacts, poutcomes,
                  min_sup, min_lift, topn):
    df = apply_filters(dp.cluster_result, age, balance, jobs, maritals, edus, housing, loan, clusters,
                        months, contacts, poutcomes)
    result, err = re_engine.mine_live_rules(df, min_support=min_sup, min_lift=min_lift,
                                             top_n_each=topn, has_temporal=dp.HAS_TEMPORAL)
    summary = filter_summary_text(len(dp.cluster_result), len(df))
    if err:
        msg = dbc.Alert(err, color="warning")
        empty_fig = go.Figure().update_layout(template=TEMPLATE)
        return html.Div(), html.Div(), empty_fig, msg, summary

    pos = result[result["prediction"] == "y_yes"]
    neg = result[result["prediction"] == "y_no"]
    cards_yes = [_rule_card(r) for _, r in pos.iterrows()] or [html.P("Tidak ditemukan aturan positif pada kriteria ini.", className="text-muted")]
    cards_no = [_rule_card(r) for _, r in neg.iterrows()] or [html.P("Tidak ditemukan aturan penolakan pada kriteria ini.", className="text-muted")]

    chart_df = result.copy()
    chart_df["label"] = chart_df.apply(lambda r: r["pattern"][:45] + ("…" if len(r["pattern"]) > 45 else ""), axis=1)
    fig = px.bar(chart_df.sort_values("lift"), x="lift", y="label", color="prediction", orientation="h",
                 color_discrete_map={"y_yes": "#16A085", "y_no": "#E8684A"},
                 title=f"Ikhtisar Aturan Asosiasi (Top {len(result)}) Berdasarkan Lift",
                 labels={"lift": "Nilai Lift", "label": ""}, hover_data={"support": True, "confidence": True})
    fig.update_layout(template=TEMPLATE, margin=dict(t=50, b=10, l=10, r=10), height=max(350, 28 * len(chart_df)))

    status = dbc.Alert(f"Berhasil mengidentifikasi {len(result)} pola signifikan dari set data yang difilter.", color="success", className="py-2 small")
    return cards_yes, cards_no, fig, status, summary

@app.callback(
    [Output("rul-f-age", "value"), Output("rul-f-balance", "value"), Output("rul-f-job", "value"),
     Output("rul-f-marital", "value"), Output("rul-f-education", "value"),
     Output("rul-f-housing", "value"), Output("rul-f-loan", "value"), Output("rul-f-cluster", "value"),
     Output("rul-f-month", "value"), Output("rul-f-contact", "value"), Output("rul-f-poutcome", "value")],
    Input("rul-f-reset", "n_clicks"), prevent_initial_call=True,
)
def reset_rul_filters(_):
    return [AGE_MIN, AGE_MAX], [BAL_MIN, BAL_MAX], None, None, None, "all", "all", None, None, None, None

# ============================================================================
# TAB 3 — ANOMALY DETECTION
# ============================================================================
tab_anomaly = dbc.Container([
    section_title("Deteksi Anomali Bisnis"),
    rationale_box(
        "Model Multivariat",
        "Algoritma Isolation Forest digunakan secara selektif untuk menilai kombinasi semua dimensi data secara bersamaan. Pendekatan ini menghasilkan deteksi anomali (sekitar 5%) yang secara praktis lebih *actionable* bagi tim operasional untuk diinvestigasi.",
        "info"
    ),
    make_filter_panel("anm", show_cluster_filter=True),
    dbc.Row([
        dbc.Col([
            html.Label("Jenis Anomali", className="fw-semibold small"),
            dcc.Dropdown(id="anm-f-type", options=[
                {"label": "Seluruh Kategori", "value": "all"},
                {"label": "Global (Titik Ekstrem Tunggal)", "value": "Global / Point Anomaly"},
                {"label": "Kontekstual (Kombinasi Pola)", "value": "Kontekstual (Contextual)"},
            ], value="all", clearable=False),
        ], md=4),
        dbc.Col([
            html.Label("Sumbu X", className="fw-semibold small"),
            dcc.Dropdown(id="anm-scatter-x", options=[{"label": c, "value": c} for c in NUMERIC_AXES], value="balance", clearable=False),
        ], md=4),
        dbc.Col([
            html.Label("Sumbu Y", className="fw-semibold small"),
            dcc.Dropdown(id="anm-scatter-y", options=[{"label": c, "value": c} for c in NUMERIC_AXES], value="duration", clearable=False),
        ], md=4),
    ], className="mb-3 g-2"),
    dbc.Row([
        dbc.Col(kpi_card("Total Tersaring", "anm-kpi-n", "Data dievaluasi", "#2c3e50"), md=3, className="mb-3"),
        dbc.Col(kpi_card("Anomali Terdeteksi", "anm-kpi-anomaly", "Kasus terisolasi", "#c0392b"), md=3, className="mb-3"),
        dbc.Col(kpi_card("Kasus Global", "anm-kpi-point", "Ekstrem absolut", "#e67e22"), md=3, className="mb-3"),
        dbc.Col(kpi_card("Kasus Kontekstual", "anm-kpi-context", "Pola interaktif", "#8e44ad"), md=3, className="mb-3"),
    ]),
    dcc.Graph(id="anm-scatter", config={"displayModeBar": True}, style={"height": "520px"}),
    section_title("Pemetaan Klasifikasi Risiko Bisnis"),
    dcc.Graph(id="anm-class-chart", config={"displayModeBar": False}),
    dbc.Row([
        dbc.Col([
            section_title("Daftar Kasus Anomali (Prioritas Investigasi)"),
            dcc.RadioItems(id="anm-topn", options=[{"label": " 10 Kasus", "value": 10}, {"label": " 50 Kasus", "value": 50}],
                           value=10, inline=True, inputStyle={"marginRight": "4px", "marginLeft": "10px"}, className="mb-3"),
        ]),
    ]),
    html.Div(id="anm-table"),
], fluid=True)

def _anm_filtered(age, balance, jobs, maritals, edus, housing, loan, clusters, atype, months=None, contacts=None, poutcomes=None):
    df = apply_filters(dp.outlier_result, age, balance, jobs, maritals, edus, housing, loan, clusters,
                        months, contacts, poutcomes)
    if atype and atype != "all":
        df = df[df["anomaly_type"] == atype]
    return df

@app.callback(
    [Output("anm-kpi-n", "children"), Output("anm-kpi-anomaly", "children"),
     Output("anm-kpi-point", "children"), Output("anm-kpi-context", "children"),
     Output("anm-class-chart", "figure"), Output("anm-f-summary", "children")],
    [Input("anm-f-age", "value"), Input("anm-f-balance", "value"), Input("anm-f-job", "value"),
     Input("anm-f-marital", "value"), Input("anm-f-education", "value"),
     Input("anm-f-housing", "value"), Input("anm-f-loan", "value"), Input("anm-f-cluster", "value"),
     Input("anm-f-month", "value"), Input("anm-f-contact", "value"), Input("anm-f-poutcome", "value"),
     Input("anm-f-type", "value")],
)
def update_anomaly_kpi(age, balance, jobs, maritals, edus, housing, loan, clusters, months, contacts, poutcomes, atype):
    df_all = apply_filters(dp.outlier_result, age, balance, jobs, maritals, edus, housing, loan, clusters,
                            months, contacts, poutcomes)
    df = _anm_filtered(age, balance, jobs, maritals, edus, housing, loan, clusters, atype, months, contacts, poutcomes)
    n_total = len(df_all)
    anomalies = df_all[df_all["Outlier"] == "Outlier"] if atype == "all" else df[df["Outlier"] == "Outlier"]
    n_anom = len(anomalies)
    n_point = (df_all["anomaly_type"] == "Global / Point Anomaly").sum()
    n_context = (df_all["anomaly_type"] == "Kontekstual (Contextual)").sum()

    if len(anomalies):
        classified = anomalies.apply(lambda r: dp.classify_with_reason(r)[0], axis=1)
        class_counts = classified.value_counts().reset_index()
        class_counts.columns = ["Kategori", "Jumlah"]
        fig = px.bar(class_counts, x="Kategori", y="Jumlah", color="Kategori", text="Jumlah",
                     color_discrete_map={"Sinyal Risiko Pemasaran": "#E8684A", "Nasabah Bernilai Tinggi": "#16A085",
                                         "Perlu Investigasi Lanjutan": "#F6BD16"},
                     title="Distribusi Profil Risiko Anomali")
        fig.update_traces(textposition="outside")
        fig.update_layout(template=TEMPLATE, showlegend=False, margin=dict(t=50, b=10, l=10, r=10))
    else:
        fig = go.Figure().update_layout(template=TEMPLATE, annotations=[dict(text="Tidak terdeteksi anomali", showarrow=False)])

    return (f"{n_total:,}", f"{n_anom:,}", f"{n_point:,}", f"{n_context:,}", fig,
            filter_summary_text(len(dp.outlier_result), n_total))

@app.callback(
    Output("anm-scatter", "figure"),
    [Input("anm-scatter-x", "value"), Input("anm-scatter-y", "value"),
     Input("anm-f-age", "value"), Input("anm-f-balance", "value"), Input("anm-f-job", "value"),
     Input("anm-f-marital", "value"), Input("anm-f-education", "value"),
     Input("anm-f-housing", "value"), Input("anm-f-loan", "value"), Input("anm-f-cluster", "value"),
     Input("anm-f-month", "value"), Input("anm-f-contact", "value"), Input("anm-f-poutcome", "value"),
     Input("anm-f-type", "value")],
)
def update_anomaly_scatter(x, y, age, balance, jobs, maritals, edus, housing, loan, clusters, months, contacts, poutcomes, atype):
    df = _anm_filtered(age, balance, jobs, maritals, edus, housing, loan, clusters, atype, months, contacts, poutcomes)
    sample = df.sample(min(5000, len(df)), random_state=1) if len(df) else df
    fig = px.scatter(
        sample, x=x, y=y, color="anomaly_type",
        color_discrete_map={"Normal": "#bdc3c7", "Global / Point Anomaly": "#e74c3c", "Kontekstual (Contextual)": "#8e44ad"},
        opacity=0.6, title=f"Visualisasi Titik Data Ekstrem: {x} vs {y}",
        category_orders={"anomaly_type": ["Normal", "Global / Point Anomaly", "Kontekstual (Contextual)"]},
        hover_data={"job": True, "marital": True, "flag_reason": True, "cluster_name": True},
    )
    fig.update_layout(template=TEMPLATE, margin=dict(t=50, b=10, l=10, r=10), legend=dict(orientation="h", y=-0.15))
    return fig

def _anomaly_row_card(row, feature_labels):
    cat, reason = dp.classify_with_reason(row)
    triggers = row["triggered_features"]
    trigger_text = (", ".join(feature_labels.get(t, t) for t in triggers)
                     if triggers else f"Tidak ada fitur tunggal ekstrem — {row['flag_reason']}")
    badge_color = dp.CLASS_TEXT_COLOR.get(cat, "#555")
    badge_bg = dp.CLASS_BADGE_COLOR.get(cat, "#eee")
    type_is_point = "Point" in row["anomaly_type"]
    return dbc.Card(dbc.CardBody([
        html.Div([
            html.Span(f"{row['cluster_name']}", className="badge badge-neutral me-2"),
            html.Span(row["anomaly_type"], className=f"badge {'badge-negative' if type_is_point else 'badge-neutral'} me-2"),
            html.Span(cat, className="badge", style={"backgroundColor": badge_bg, "color": badge_color}),
        ], className="mb-3"),
        html.P([html.B("Profil Nasabah: "), f"Usia {int(row['age'])} th, {row.get('job','-')}, {row.get('marital','-')}, "
                f"saldo {row['balance']:,.0f}, durasi panggilan {row['duration']:.0f} detik, "
                f"frekuensi kontak {int(row['campaign'])}x (kampanye ini) / {int(row['previous'])}x (histori)."],
               className="small mb-1", style={"whiteSpace": "normal"}),
        html.P([html.B("Fitur Pemicu: "), trigger_text], className="small mb-1 text-muted", style={"whiteSpace": "normal"}),
        html.P([html.B("Catatan Bisnis: "), reason], className="small mb-0 text-muted", style={"whiteSpace": "normal"}),
    ]), className="shadow-sm mb-3")

@app.callback(
    Output("anm-table", "children"),
    [Input("anm-topn", "value"),
     Input("anm-f-age", "value"), Input("anm-f-balance", "value"), Input("anm-f-job", "value"),
     Input("anm-f-marital", "value"), Input("anm-f-education", "value"),
     Input("anm-f-housing", "value"), Input("anm-f-loan", "value"), Input("anm-f-cluster", "value"),
     Input("anm-f-month", "value"), Input("anm-f-contact", "value"), Input("anm-f-poutcome", "value"),
     Input("anm-f-type", "value")],
)
def update_anomaly_table(topn, age, balance, jobs, maritals, edus, housing, loan, clusters, months, contacts, poutcomes, atype):
    df = _anm_filtered(age, balance, jobs, maritals, edus, housing, loan, clusters, atype, months, contacts, poutcomes)
    anomalies = df[df["Outlier"] == "Outlier"].sort_values("anomaly_score").head(topn)
    if anomalies.empty:
        return dbc.Alert("Tidak ditemukan entri anomali pada kriteria ini.", color="secondary")
    cards = [_anomaly_row_card(r, dp.FEATURE_LABELS_ID) for _, r in anomalies.iterrows()]
    return html.Div(cards)

@app.callback(
    [Output("anm-f-age", "value"), Output("anm-f-balance", "value"), Output("anm-f-job", "value"),
     Output("anm-f-marital", "value"), Output("anm-f-education", "value"),
     Output("anm-f-housing", "value"), Output("anm-f-loan", "value"), Output("anm-f-cluster", "value"),
     Output("anm-f-month", "value"), Output("anm-f-contact", "value"), Output("anm-f-poutcome", "value")],
    Input("anm-f-reset", "n_clicks"), prevent_initial_call=True,
)
def reset_anm_filters(_):
    return [AGE_MIN, AGE_MAX], [BAL_MIN, BAL_MAX], None, None, None, "all", "all", None, None, None, None

# ============================================================================
# LAYOUT UTAMA
# ============================================================================
header = dbc.Navbar(
    dbc.Container([
        html.Div([
            dbc.NavbarBrand("BANK MARKETING ANALYTICS", className="fw-bold fs-4 mb-0"),
        ], className="d-flex align-items-center"),
        html.Div("Knowledge Discovery Dashboard · Kelompok 7", className="text-white-50 small"),
    ], fluid=True),
    dark=True, className="mb-4 shadow-sm app-navbar",
)

app.layout = dbc.Container([
    header,
    dbc.Tabs([
        dbc.Tab(tab_summary, label="Ikhtisar Kinerja", tab_id="tab-summary", className="pt-3"),
        dbc.Tab(tab_segmentation, label="Segmentasi Nasabah", tab_id="tab-seg", className="pt-3"),
        dbc.Tab(tab_rules, label="Association Rules", tab_id="tab-rules", className="pt-3"),
        dbc.Tab(tab_anomaly, label="Deteksi Anomali", tab_id="tab-anomaly", className="pt-3"),
    ], active_tab="tab-summary", className="mb-4"),
    html.Hr(className="my-4"),
    html.P("Dashboard Analisis Data Perbankan — Kelompok 7",
           className="app-footer text-center mb-4"),
], fluid=True, style={"minHeight": "100vh"})

_default_key = _hkey([AGE_MIN, AGE_MAX], [BAL_MIN, BAL_MAX], None, None, None, "all", "all", None, None, None, None)
_segmentation_core(_default_key)  # warm-up: request pertama dengan filter default jadi instan

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8050)), debug=False)