import streamlit as st
import pandas as pd
import numpy as np
import json
import urllib.request
from scipy import stats
from scipy.stats.mstats import winsorize
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium

# ==============================================================================
# 1. KONFIGURASI HALAMAN & ARSITEKTUR CSS (RICH BENTO + SLATE TEAL & GOLD)
# ==============================================================================
st.set_page_config(
    page_title="NusaGap — Pemetaan Spasial & Multivariat IPM 2026",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --bg-canvas: #E6ECEB;
        --slate-dark: #364947;
        --slate-deeper: #263533;
        --ochre-gold: #D49B2A;
        --ochre-hover: #BD861D;
        --coral-alert: #C85A53;
        --text-primary: #182423;
        --text-muted: #5C6E6C;
        --card-surface: #FFFFFF;
        --border-subtle: rgba(54, 73, 71, 0.09);
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        scroll-behavior: smooth;
    }

    @keyframes fadeSlideUp {
        0% { opacity: 0; transform: translateY(14px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulseDot {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.4; transform: scale(1.25); }
    }

    .stApp {
        background-color: var(--bg-canvas);
        color: var(--text-primary);
    }

    .block-container {
        padding-top: 1.25rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1480px;
    }

    /* Sidebar Deep Slate Teal */
    [data-testid="stSidebar"] {
        background-color: var(--slate-dark) !important;
        border-top-right-radius: 26px;
        border-bottom-right-radius: 26px;
        box-shadow: 6px 0 28px rgba(24, 36, 35, 0.14);
    }
    [data-testid="stSidebar"] * {
        color: #F2F6F6 !important;
    }
    [data-testid="stSidebar"] .stSelectbox label {
        color: #B8C9C7 !important;
        font-size: 0.75rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: var(--slate-deeper) !important;
        border: 1px solid #4C6360 !important;
        border-radius: 12px !important;
        transition: all 0.25s ease;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] > div:hover {
        border-color: var(--ochre-gold) !important;
    }

    /* Top Navigation Pill Bar */
    div[role="radiogroup"] {
        background: #FFFFFF;
        padding: 0.38rem;
        border-radius: 999px;
        display: inline-flex;
        gap: 0.3rem;
        box-shadow: 0 4px 16px rgba(54, 73, 71, 0.05);
        border: 1px solid var(--border-subtle);
        margin-bottom: 1rem;
    }
    div[role="radiogroup"] label {
        background: transparent !important;
        border-radius: 999px !important;
        padding: 0.45rem 1.2rem !important;
        margin: 0 !important;
        transition: all 0.28s cubic-bezier(0.16, 1, 0.3, 1) !important;
        border: none !important;
    }
    div[role="radiogroup"] label:hover {
        background: #F0F5F4 !important;
    }
    div[role="radiogroup"] label[data-checked="true"] {
        background: var(--slate-dark) !important;
        box-shadow: 0 4px 12px rgba(54, 73, 71, 0.22);
    }
    div[role="radiogroup"] label[data-checked="true"] p {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    div[role="radiogroup"] label p {
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: var(--text-muted) !important;
    }
    div[role="radiogroup"] label > div:first-child {
        display: none !important;
    }

    /* Header Command Bar */
    .top-header {
        background: var(--card-surface);
        border-radius: 22px;
        padding: 1.25rem 1.75rem;
        margin-bottom: 0.9rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 6px 24px rgba(54, 73, 71, 0.045);
        border: 1px solid var(--border-subtle);
        animation: fadeSlideUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    }
    .brand-title {
        font-size: 1.6rem;
        font-weight: 800;
        color: var(--text-primary);
        margin: 0;
        letter-spacing: -0.025em;
    }
    .brand-subtitle {
        font-size: 0.85rem;
        color: var(--text-muted);
        margin-top: 0.15rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: #FDF7EA;
        color: #A8730E;
        border: 1px solid #F1D79B;
        padding: 0.45rem 1rem;
        border-radius: 999px;
        font-size: 0.79rem;
        font-weight: 700;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: var(--ochre-gold);
        animation: pulseDot 2s infinite ease-in-out;
    }

    /* Bento Card */
    .bento-card {
        background: var(--card-surface);
        border-radius: 20px;
        padding: 1.3rem 1.45rem;
        box-shadow: 0 4px 18px rgba(54, 73, 71, 0.04);
        border: 1px solid var(--border-subtle);
        transition: transform 0.28s cubic-bezier(0.16, 1, 0.3, 1),
                    box-shadow 0.28s cubic-bezier(0.16, 1, 0.3, 1),
                    border-color 0.28s ease;
        animation: fadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    }
    .bento-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 26px rgba(54, 73, 71, 0.085);
        border-color: rgba(54, 73, 71, 0.18);
    }

    .bento-dark {
        background: linear-gradient(145deg, #364947 0%, #243331 100%);
        color: #FFFFFF;
        border-radius: 20px;
        padding: 1.45rem;
        box-shadow: 0 10px 28px rgba(36, 51, 49, 0.22);
        transition: transform 0.28s cubic-bezier(0.16, 1, 0.3, 1);
        animation: fadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    }
    .bento-dark:hover {
        transform: translateY(-3px);
    }

    .section-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 0.45rem;
    }
    .kpi-value {
        font-size: 2.05rem;
        font-weight: 800;
        color: var(--text-primary);
        line-height: 1.1;
        letter-spacing: -0.02em;
    }
    .kpi-badge {
        display: inline-block;
        margin-top: 0.55rem;
        padding: 0.24rem 0.68rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 700;
    }
    .badge-teal { background: #E7F1F0; color: #2B5450; }
    .badge-gold { background: #FDF6E7; color: #B07910; }
    .badge-coral { background: #FDECEB; color: #B53E35; }

    /* Legenda Peta Kustom */
    .map-legend {
        display: flex;
        flex-wrap: wrap;
        gap: 1rem;
        margin-top: 0.55rem;
        font-size: 0.76rem;
        font-weight: 600;
        color: #485957;
    }
    .legend-dot {
        display: inline-block;
        width: 11px;
        height: 11px;
        border-radius: 3px;
        margin-right: 5px;
        vertical-align: middle;
    }

    /* Ranking Item List */
    .rank-item {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.52rem 0.7rem;
        border-radius: 11px;
        background: #F7FAFA;
        margin-bottom: 0.45rem;
        border: 1px solid #EAF0EF;
        font-size: 0.82rem;
    }
    .rank-num {
        font-weight: 800;
        color: var(--slate-dark);
        margin-right: 0.5rem;
    }

    /* Rounded Container untuk Folium Iframe */
    iframe[title="streamlit_folium.st_folium"] {
        border-radius: 14px !important;
        border: 1px solid #E2EAE9 !important;
    }

    .stButton > button, .stDownloadButton > button {
        background-color: var(--ochre-gold) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
        font-size: 0.82rem !important;
        padding: 0.52rem 1.35rem !important;
        box-shadow: 0 4px 14px rgba(212, 155, 42, 0.28) !important;
        transition: all 0.25s ease !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: var(--ochre-hover) !important;
        transform: translateY(-2px);
    }

    [data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. LOAD GEOJSON INDONESIA & DATA CLUSTERING MULTIVARIAT (CACHED)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_indonesia_geojson():
    urls = [
        "https://raw.githubusercontent.com/superpikar/indonesia-geojson/master/indonesia-province-simple.json",
        "https://raw.githubusercontent.com/ans-4175/peta-indonesia-geojson/master/indonesia-prov.geojson"
    ]
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=8) as response:
                return json.loads(response.read().decode())
        except Exception:
            continue
    return None

def normalize_prov_name(name):
    s = str(name).upper().strip()
    s = s.replace("PROVINSI ", "").replace("PROV. ", "")
    mapping_alias = {
        "DKI JAKARTA": "DKI JAKARTA",
        "DAERAH KHUSUS IBUKOTA JAKARTA": "DKI JAKARTA",
        "DI YOGYAKARTA": "DAERAH ISTIMEWA YOGYAKARTA",
        "D.I. YOGYAKARTA": "DAERAH ISTIMEWA YOGYAKARTA",
        "KEP. BANGKA BELITUNG": "KEPULAUAN BANGKA BELITUNG",
        "KEP. RIAU": "KEPULAUAN RIAU",
        "PAPUA BARAT DAYA": "PAPUA BARAT",
        "PAPUA PEGUNUNGAN": "PAPUA",
        "PAPUA TENGAH": "PAPUA",
        "PAPUA SELATAN": "PAPUA"
    }
    return mapping_alias.get(s, s)

@st.cache_data
def load_and_process_data():
    df = pd.read_excel("Gabungan 4 Dataset 2026.xlsx")
    df.columns = df.columns.str.strip()

    col_ipm = [c for c in df.columns if "IPM" in c][0]
    col_peng = [c for c in df.columns if "Pengeluaran" in c][0]
    col_hls = [c for c in df.columns if "HLS" in c][0]
    col_rls = [c for c in df.columns if "RLS" in c][0]
    fitur = [col_ipm, col_peng, col_hls, col_rls]

    kandidat_wil = [c for c in df.columns if any(k in c.lower() for k in ["wilayah", "kab", "kota", "daerah"])]
    col_wilayah = kandidat_wil[0] if kandidat_wil else df.columns[1]

    kandidat_prov = [c for c in df.columns if "prov" in c.lower()]
    col_prov = kandidat_prov[0] if kandidat_prov else df.columns[0]

    for c in fitur:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=fitur).reset_index(drop=True)
    df["Prov_Norm"] = df[col_prov].apply(normalize_prov_name)

    # Winsorizing 5% - 95% & Standardisasi Z-Score
    df_wins = df[fitur].copy()
    for c in fitur:
        df_wins[c] = winsorize(df_wins[c], limits=[0.05, 0.05])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_wins)

    # Pemodelan 4 Algoritma
    k_opt = 3
    kmeans = KMeans(n_clusters=k_opt, random_state=42, n_init=10)
    df["K-Means"] = kmeans.fit_predict(X_scaled)

    hc = AgglomerativeClustering(n_clusters=k_opt, linkage="ward")
    df["Hierarchical Ward"] = hc.fit_predict(X_scaled)

    gmm = GaussianMixture(n_components=k_opt, covariance_type="full", random_state=42)
    df["Gaussian Mixture"] = gmm.fit_predict(X_scaled)

    dbscan = DBSCAN(eps=1.0, min_samples=5)
    df["DBSCAN"] = dbscan.fit_predict(X_scaled)

    for m in ["K-Means", "Hierarchical Ward", "Gaussian Mixture"]:
        order = df.groupby(m)[col_ipm].mean().sort_values(ascending=False).index
        mapping = {
            order[0]: "Klaster 1 — Maju (Tinggi)",
            order[1]: "Klaster 2 — Berkembang (Menengah)",
            order[2]: "Klaster 3 — Tertinggal (Rendah)"
        }
        df[f"{m}_Label"] = df[m].map(mapping)

    df["DBSCAN_Label"] = df["DBSCAN"].apply(
        lambda x: "Outlier / Noise (-1)" if x == -1 else f"Klaster {x + 1}"
    )

    eval_rows = []
    for m in ["K-Means", "Hierarchical Ward", "Gaussian Mixture", "DBSCAN"]:
        labels = df[m]
        mask = labels != -1
        if len(set(labels[mask])) > 1:
            sil = silhouette_score(X_scaled[mask], labels[mask])
            dbi = davies_bouldin_score(X_scaled[mask], labels[mask])
            chi = calinski_harabasz_score(X_scaled[mask], labels[mask])
            n_clust = len(set(labels[mask]))
            n_noise = int((labels == -1).sum())
        else:
            sil, dbi, chi, n_clust, n_noise = np.nan, np.nan, np.nan, 1, int((labels == -1).sum())

        eval_rows.append({
            "Metode Clustering": m,
            "Jumlah Klaster": n_clust,
            "Noise Points": n_noise,
            "Silhouette Score": round(sil, 4),
            "Davies-Bouldin Index": round(dbi, 4),
            "Calinski-Harabasz": round(chi, 2)
        })
    df_eval = pd.DataFrame(eval_rows)

    return df, df_eval, scaler, kmeans, fitur, col_wilayah, col_prov

df, df_eval, scaler, kmeans_model, fitur, col_wilayah, col_prov = load_and_process_data()
geojson_indo = load_indonesia_geojson()
col_ipm, col_peng, col_hls, col_rls = fitur

# ==============================================================================
# 3. FUNGSI PEMBUAT PETA FOLIUM (LEAFLET + ESRI LIGHT GRAY)
# ==============================================================================
def build_indonesia_folium_map(df_all, label_column):
    prov_agg = df_all.groupby("Prov_Norm").agg(
        Rerata_IPM=(col_ipm, "mean"),
        Rerata_Pengeluaran=(col_peng, "mean"),
        Rerata_HLS=(col_hls, "mean"),
        Rerata_RLS=(col_rls, "mean"),
        Jumlah_Wilayah=(col_wilayah, "count"),
        Dominan_Klaster=(label_column, lambda x: x.value_counts().index[0])
    ).reset_index()

    stats_lookup = prov_agg.set_index("Prov_Norm").to_dict(orient="index")

    # Peta dasar Esri Light Gray (mirip persis dengan referensi Leaflet)
    m = folium.Map(
        location=[-2.4, 118.0],
        zoom_start=5,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Esri Light Gray"
    )
    # Tambahkan layer label batas & nama laut/negara tipis
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        attr="Esri Reference",
        overlay=True,
        control=False
    ).add_to(m)

    if geojson_indo is not None:
        sample_props = geojson_indo["features"][0]["properties"]
        prop_key = next(
            (k for k in ["Propinsi", "PROVINSI", "NAME_1", "name", "provinsi"] if k in sample_props),
            list(sample_props.keys())[0]
        )

        # Injeksi statistik agregat ke setiap feature GeoJSON untuk tooltip
        geojson_copy = json.loads(json.dumps(geojson_indo))
        for feat in geojson_copy["features"]:
            raw_name = feat["properties"].get(prop_key, "")
            norm_name = normalize_prov_name(raw_name)
            st_data = stats_lookup.get(norm_name, None)

            if st_data:
                feat["properties"]["Nama_Prov"] = norm_name.title()
                feat["properties"]["Dominan"] = st_data["Dominan_Klaster"]
                feat["properties"]["IPM_Str"] = f"{st_data['Rerata_IPM']:.2f}"
                feat["properties"]["Peng_Str"] = f"Rp {st_data['Rerata_Pengeluaran']:,.0f} rb"
                feat["properties"]["Edu_Str"] = f"HLS {st_data['Rerata_HLS']:.2f} thn | RLS {st_data['Rerata_RLS']:.2f} thn"
                feat["properties"]["Kab_Str"] = f"{st_data['Jumlah_Wilayah']} Kabupaten/Kota"
                feat["properties"]["IPM_Val"] = st_data["Rerata_IPM"]
            else:
                feat["properties"]["Nama_Prov"] = str(raw_name).title()
                feat["properties"]["Dominan"] = "Data Tidak Tersedia"
                feat["properties"]["IPM_Str"] = "-"
                feat["properties"]["Peng_Str"] = "-"
                feat["properties"]["Edu_Str"] = "-"
                feat["properties"]["Kab_Str"] = "-"
                feat["properties"]["IPM_Val"] = None

        def get_fill_color(ipm_val):
            if ipm_val is None:
                return "#DCE3E2"
            if ipm_val >= 78.0:
                return "#364947"  # Deep Slate Teal (Sangat Tinggi / Maju)
            elif ipm_val >= 74.5:
                return "#5F837F"  # Sage Teal (Menengah Atas)
            elif ipm_val >= 71.5:
                return "#E5A93B"  # Warm Ochre Gold (Menengah)
            elif ipm_val >= 68.0:
                return "#E3743B"  # Terracotta Orange (Menengah Bawah)
            else:
                return "#D14949"  # Crimson Coral (Tertinggal / Prioritas)

        def style_function(feature):
            val = feature["properties"].get("IPM_Val")
            return {
                "fillColor": get_fill_color(val),
                "color": "#FFFFFF",
                "weight": 1.3,
                "fillOpacity": 0.88
            }

        def highlight_function(feature):
            return {
                "weight": 2.6,
                "color": "#182423",
                "fillOpacity": 0.96
            }

        tooltip = folium.GeoJsonTooltip(
            fields=["Nama_Prov", "Dominan", "IPM_Str", "Peng_Str", "Edu_Str", "Kab_Str"],
            aliases=["Provinsi:", "Tipologi Dominan:", "Rerata IPM:", "Pengeluaran/Kapita:", "Pendidikan:", "Cakupan:"],
            localize=True,
            sticky=True,
            style=(
                "background-color: #FFFFFF; color: #182423; font-family: 'Plus Jakarta Sans', sans-serif; "
                "font-size: 12px; padding: 10px 12px; border-radius: 10px; "
                "box-shadow: 0 6px 20px rgba(0,0,0,0.14); border: 1px solid #DCE4E3;"
            )
        )

        folium.GeoJson(
            geojson_copy,
            style_function=style_function,
            highlight_function=highlight_function,
            tooltip=tooltip
        ).add_to(m)

    return m

# ==============================================================================
# 4. SIDEBAR KONTROL PARAMETER & IDENTITAS TIM
# ==============================================================================
with st.sidebar:
    st.markdown("""
        <div style="padding: 0.6rem 0.4rem 1.3rem 0.4rem; border-bottom: 1px solid #485E5B; margin-bottom: 1.2rem;">
            <div style="display:flex; align-items:center; gap:0.75rem;">
                <svg width="34" height="34" viewBox="0 0 36 36" fill="none">
                    <rect width="36" height="36" rx="10" fill="#263533" stroke="#D49B2A" stroke-width="1.8"/>
                    <circle cx="18" cy="18" r="7" stroke="#D49B2A" stroke-width="2"/>
                    <circle cx="18" cy="18" r="2.5" fill="#FFFFFF"/>
                </svg>
                <div>
                    <div style="font-weight:800; font-size:1.2rem; letter-spacing:0.04em; line-height:1.1;">NUSAGAP</div>
                    <div style="font-size:0.72rem; color:#B4C7C5; margin-top:2px;">Spatial & Multivariate Analytics</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    metode_pilih = st.selectbox(
        "Algoritma Pemodelan",
        ["K-Means", "Hierarchical Ward", "Gaussian Mixture", "DBSCAN"],
        index=0
    )

    prov_list = ["Seluruh Indonesia (514 Wilayah)"] + sorted(df[col_prov].dropna().unique().tolist())
    prov_pilih = st.selectbox("Cakupan Wilayah Administratif", prov_list)

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    csv_export = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh Data Hasil Klaster (CSV)",
        data=csv_export,
        file_name="NusaGap_Hasil_Clustering_2026.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.markdown("""
        <div style="margin-top:1.8rem; background:#263533; padding:1rem; border-radius:16px; border:1px solid #465B58;">
            <div style="font-size:0.71rem; font-weight:700; color:#EAB64D; letter-spacing:0.06em; text-transform:uppercase;">
                Tim Peneliti — Kelompok 5
            </div>
            <div style="font-size:0.78rem; color:#DCE6E5; margin-top:0.45rem; line-height:1.55;">
                Khaira Humaira<br>
                Shelma Nasywa Ramadhani Munir<br>
                Khashia Arifa Zahra
            </div>
            <div style="font-size:0.71rem; color:#9FB3B0; margin-top:0.5rem;">
                S-1 Kecerdasan Artifisial • UNESA 2026
            </div>
        </div>
    """, unsafe_allow_html=True)

df_view = df.copy() if prov_pilih.startswith("Seluruh") else df[df[col_prov] == prov_pilih].copy()
label_col = f"{metode_pilih}_Label"

COLOR_MAP = {
    "Klaster 1 — Maju (Tinggi)": "#364947",
    "Klaster 2 — Berkembang (Menengah)": "#D49B2A",
    "Klaster 3 — Tertinggal (Rendah)": "#C85A53",
    "Outlier / Noise (-1)": "#8E9E9C",
    "Klaster 1": "#364947",
    "Klaster 2": "#D49B2A",
    "Klaster 3": "#C85A53"
}

# ==============================================================================
# 5. HEADER COMMAND BAR & TOP PILL NAVIGATION
# ==============================================================================
st.markdown(f"""
<div class="top-header">
    <div>
        <div class="brand-title">NusaGap Spatial Command Center</div>
        <div class="brand-subtitle">Pemetaan Geografis dan Segmentasi Multivariat Ketimpangan Pembangunan Manusia Indonesia 2026</div>
    </div>
    <div style="display:flex; gap:0.75rem; align-items:center;">
        <span class="status-pill">
            <span class="status-dot"></span>
            Model Aktif: {metode_pilih}
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

menu = st.radio(
    "Navigasi",
    ["Command Center", "Eksplorasi & Komparasi Wilayah", "Evaluasi Model & Statistik", "Simulator Kebijakan"],
    horizontal=True,
    label_visibility="collapsed"
)

# ==============================================================================
# 6. HALAMAN 1: COMMAND CENTER (RICH BENTO + PETA LEAFLET FOLIUM + RANKING)
# ==============================================================================
if menu == "Command Center":
    # --- BARIS 1: 4 KARTU KPI UTAMA ---
    k1, k2, k3, k4 = st.columns(4, gap="medium")

    cnt_maju = (df_view[label_col] == "Klaster 1 — Maju (Tinggi)").sum()
    cnt_berkembang = (df_view[label_col] == "Klaster 2 — Berkembang (Menengah)").sum()
    cnt_tertinggal = (df_view[label_col] == "Klaster 3 — Tertinggal (Rendah)").sum()
    total_v = max(len(df_view), 1)
    mean_ipm = df_view[col_ipm].mean()

    with k1:
        st.markdown(f"""
        <div class="bento-card">
            <div class="section-eyebrow">Rerata IPM Cakupan</div>
            <div class="kpi-value">{mean_ipm:.2f}</div>
            <span class="kpi-badge badge-teal">{len(df_view)} Kabupaten / Kota</span>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class="bento-card">
            <div class="section-eyebrow">Klaster 1 — Maju</div>
            <div class="kpi-value">{cnt_maju}</div>
            <span class="kpi-badge badge-teal">{cnt_maju/total_v*100:.1f}% wilayah unggul</span>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown(f"""
        <div class="bento-card">
            <div class="section-eyebrow">Klaster 2 — Berkembang</div>
            <div class="kpi-value">{cnt_berkembang}</div>
            <span class="kpi-badge badge-gold">{cnt_berkembang/total_v*100:.1f}% wilayah transisi</span>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown(f"""
        <div class="bento-card">
            <div class="section-eyebrow">Klaster 3 — Tertinggal</div>
            <div class="kpi-value">{cnt_tertinggal}</div>
            <span class="kpi-badge badge-coral">{cnt_tertinggal/total_v*100:.1f}% prioritas akselerasi</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # --- BARIS 2: HERO BENTO (PETA LEAFLET FOLIUM + GAUGE & RINGKASAN) ---
    c_map, c_side = st.columns([2.2, 1.0], gap="medium")

    with c_map:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        m_head1, m_head2 = st.columns([2, 1.15])
        with m_head1:
            st.markdown(f"<div class='section-eyebrow'>Peta Geografis & Proyeksi Klaster ({metode_pilih})</div>", unsafe_allow_html=True)
        with m_head2:
            view_mode = st.selectbox(
                "Mode Visualisasi",
                ["Peta Spasial Indonesia (Leaflet)", "Proyeksi 2D Multivariat", "Ruang 3D Klaster"],
                label_visibility="collapsed"
            )

        if view_mode == "Peta Spasial Indonesia (Leaflet)":
            folium_map = build_indonesia_folium_map(df, label_col)
            st_folium(folium_map, use_container_width=True, height=375, returned_objects=[])
            st.markdown("""
            <div class="map-legend">
                <span><span class="legend-dot" style="background:#364947;"></span>IPM ≥ 78.0 (Maju)</span>
                <span><span class="legend-dot" style="background:#5F837F;"></span>74.5 – 77.9</span>
                <span><span class="legend-dot" style="background:#E5A93B;"></span>71.5 – 74.4 (Menengah)</span>
                <span><span class="legend-dot" style="background:#E3743B;"></span>68.0 – 71.4</span>
                <span><span class="legend-dot" style="background:#D14949;"></span>&lt; 68.0 (Tertinggal)</span>
            </div>
            """, unsafe_allow_html=True)

        elif view_mode == "Ruang 3D Klaster":
            fig_3d = px.scatter_3d(
                df_view,
                x=col_peng,
                y=col_rls,
                z=col_ipm,
                color=label_col,
                hover_name=col_wilayah,
                color_discrete_map=COLOR_MAP,
                labels={col_peng: "Pengeluaran", col_rls: "RLS (Thn)", col_ipm: "IPM", label_col: "Tipologi"},
                height=405
            )
            fig_3d.update_traces(marker=dict(size=5, opacity=0.88))
            fig_3d.update_layout(
                margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title=None)
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        else:
            fig_2d = px.scatter(
                df_view,
                x=col_peng,
                y=col_ipm,
                color=label_col,
                hover_name=col_wilayah,
                hover_data={col_prov: True, col_hls: ':.2f', col_rls: ':.2f', col_peng: ':,.0f'},
                color_discrete_map=COLOR_MAP,
                labels={
                    col_peng: "Pengeluaran per Kapita (Ribu Rp)",
                    col_ipm: "Indeks Pembangunan Manusia (IPM)",
                    label_col: "Tipologi"
                },
                height=405
            )
            fig_2d.update_traces(marker=dict(size=10, opacity=0.86, line=dict(width=0.6, color="#FFFFFF")))
            fig_2d.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#F7FAFA",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
                font=dict(family="Plus Jakarta Sans", size=11)
            )
            st.plotly_chart(fig_2d, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with c_side:
        row_metric = df_eval[df_eval["Metode Clustering"] == metode_pilih].iloc[0]
        sil_val = row_metric["Silhouette Score"]
        dbi_val = row_metric["Davies-Bouldin Index"]
        max_row = df_view.loc[df_view[col_ipm].idxmax()]
        min_row = df_view.loc[df_view[col_ipm].idxmin()]

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=sil_val if not np.isnan(sil_val) else 0,
            number={'font': {'size': 32, 'color': '#182423', 'family': 'Plus Jakarta Sans'}},
            gauge={
                'axis': {'range': [0, 1], 'tickwidth': 1, 'tickcolor': "#9AA9A7"},
                'bar': {'color': "#D49B2A"},
                'bgcolor': "#EBF0F0",
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 0.4], 'color': '#F4ECE6'},
                    {'range': [0.4, 0.7], 'color': '#E3ECEB'},
                    {'range': [0.7, 1], 'color': '#D2E3E1'}
                ],
            }
        ))
        fig_gauge.update_layout(height=160, margin=dict(l=15, r=15, t=15, b=5), paper_bgcolor="rgba(0,0,0,0)")

        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("<div class='section-eyebrow'>Validitas Kohesi Klaster</div>", unsafe_allow_html=True)
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown(f"""
            <div style="text-align:center; font-size:0.78rem; color:#5C6E6C; margin-top:-0.4rem;">
                <b>Silhouette Score</b> • DBI: <b>{dbi_val}</b> • CHI: <b>{row_metric['Calinski-Harabasz']}</b>
            </div>
            <hr style="margin:0.8rem 0; border-color:#EEF3F2;">
            <div style="background:#F5F9F8; border-left:3.5px solid #364947; padding:0.6rem 0.75rem; border-radius:9px; margin-bottom:0.6rem;">
                <div style="font-size:0.68rem; font-weight:700; color:#4A615E;">TERTINGGI</div>
                <div style="font-size:0.84rem; font-weight:700; color:#182423;">{max_row[col_wilayah]} ({max_row[col_ipm]:.2f})</div>
            </div>
            <div style="background:#FDF4F3; border-left:3.5px solid #C85A53; padding:0.6rem 0.75rem; border-radius:9px;">
                <div style="font-size:0.68rem; font-weight:700; color:#B53E35;">TERENDAH (GAP {max_row[col_ipm] - min_row[col_ipm]:.2f})</div>
                <div style="font-size:0.84rem; font-weight:700; color:#182423;">{min_row[col_wilayah]} ({min_row[col_ipm]:.2f})</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # --- BARIS 3: ANALITIK MENDALAM (TOP/BOTTOM 5 + DISTRIBUSI PROVINSI + PROFILING) ---
    b1, b2, b3 = st.columns([1.05, 1.15, 1.0], gap="medium")

    with b1:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("<div class='section-eyebrow'>Peringkat Ekstrem IPM Wilayah</div>", unsafe_allow_html=True)
        tab_rank = st.radio("Kategori", ["Top 5 Tertinggi", "Bottom 5 Terendah"], horizontal=True, label_visibility="collapsed")
        if tab_rank == "Top 5 Tertinggi":
            sub_rank = df_view.nlargest(5, col_ipm)[[col_wilayah, col_prov, col_ipm]]
            badge_col = "#364947"
        else:
            sub_rank = df_view.nsmallest(5, col_ipm)[[col_wilayah, col_prov, col_ipm]]
            badge_col = "#C85A53"

        html_list = ""
        for idx_r, (_, r) in enumerate(sub_rank.iterrows(), start=1):
            html_list += f"""
            <div class="rank-item">
                <div>
                    <span class="rank-num">0{idx_r}</span>
                    <strong>{r[col_wilayah]}</strong><br>
                    <span style="font-size:0.71rem; color:#617371; margin-left:1.55rem;">{r[col_prov]}</span>
                </div>
                <span style="background:{badge_col}; color:#FFF; padding:0.2rem 0.55rem; border-radius:8px; font-weight:700; font-size:0.78rem;">
                    {r[col_ipm]:.2f}
                </span>
            </div>
            """
        st.markdown(html_list, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with b2:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("<div class='section-eyebrow'>Komposisi Klaster pada 8 Provinsi Terpadat</div>", unsafe_allow_html=True)
        top_provs = df[col_prov].value_counts().head(8).index
        df_top_prov = df[df[col_prov].isin(top_provs)]
        prov_stack = df_top_prov.groupby([col_prov, label_col]).size().reset_index(name="Jumlah")

        fig_stack = px.bar(
            prov_stack,
            x="Jumlah",
            y=col_prov,
            color=label_col,
            orientation="h",
            color_discrete_map=COLOR_MAP,
            height=295
        )
        fig_stack.update_layout(
            barmode="stack",
            margin=dict(l=5, r=5, t=5, b=5),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#F7FAFA",
            xaxis_title="Jumlah Kab/Kota",
            yaxis_title=None,
            showlegend=False,
            font=dict(family="Plus Jakarta Sans", size=10.5)
        )
        st.plotly_chart(fig_stack, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with b3:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("<div class='section-eyebrow'>Proporsi Tipologi Nasional</div>", unsafe_allow_html=True)
        comp = df_view[label_col].value_counts().reset_index()
        comp.columns = ["Tipologi", "Jumlah"]
        fig_donut = px.pie(
            comp, values="Jumlah", names="Tipologi", hole=0.6,
            color="Tipologi", color_discrete_map=COLOR_MAP, height=295
        )
        fig_donut.update_layout(
            margin=dict(l=5, r=5, t=5, b=5),
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=True,
            legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5, font=dict(size=10))
        )
        st.plotly_chart(fig_donut, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    # --- BARIS 4: TABEL PROFILING LENGKAP ---
    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.markdown(f"<div class='section-eyebrow'>Matriks Profiling Karakteristik Rata-Rata Indikator ({metode_pilih})</div>", unsafe_allow_html=True)
    prof_df = df_view.groupby(label_col)[fitur].mean().round(2)
    prof_df["Jumlah Kabupaten/Kota"] = df_view[label_col].value_counts()
    prof_df["Proporsi (%)"] = (prof_df["Jumlah Kabupaten/Kota"] / len(df_view) * 100).round(2)
    st.dataframe(prof_df.sort_values(by=col_ipm, ascending=False), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# 7. HALAMAN 2: EKSPLORASI & HEAD-TO-HEAD KOMPARASI WILAYAH
# ==============================================================================
elif menu == "Eksplorasi & Komparasi Wilayah":
    c_search, c_detail = st.columns([1.45, 1.25], gap="medium")

    with c_search:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("<div class='section-eyebrow'>Direktori & Perbandingan Antarwilayah</div>", unsafe_allow_html=True)

        col_sel1, col_sel2 = st.columns(2)
        semua_wil = sorted(df[col_wilayah].unique())
        default_idx1 = semua_wil.index("Kota Surabaya") if "Kota Surabaya" in semua_wil else 0
        default_idx2 = semua_wil.index("Kabupaten Nduga") if "Kabupaten Nduga" in semua_wil else min(1, len(semua_wil)-1)

        with col_sel1:
            wilayah_a = st.selectbox("Wilayah Utama (A)", semua_wil, index=default_idx1)
        with col_sel2:
            wilayah_b = st.selectbox("Wilayah Pembanding (B)", semua_wil, index=default_idx2)

        klaster_filter = st.multiselect(
            "Filter Tipologi pada Tabel:",
            options=df[label_col].unique().tolist(),
            default=df[label_col].unique().tolist()
        )
        df_filtered = df_view[df_view[label_col].isin(klaster_filter)][
            [col_prov, col_wilayah, col_ipm, col_peng, col_hls, col_rls, label_col]
        ]
        st.dataframe(df_filtered.sort_values(by=col_ipm, ascending=False), use_container_width=True, height=340)
        st.markdown('</div>', unsafe_allow_html=True)

    with c_detail:
        row_a = df[df[col_wilayah] == wilayah_a].iloc[0]
        row_b = df[df[col_wilayah] == wilayah_b].iloc[0]
        rank_a = int((df[col_ipm] > row_a[col_ipm]).sum() + 1)
        rank_b = int((df[col_ipm] > row_b[col_ipm]).sum() + 1)

        st.markdown(f"""
        <div class="bento-dark">
            <div style="font-size:0.73rem; color:#EAB64D; font-weight:700; letter-spacing:0.06em; text-transform:uppercase;">
                Komparasi Head-to-Head ({metode_pilih})
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:1rem; margin-top:0.85rem;">
                <div style="background:#263533; padding:1rem; border-radius:14px; border:1px solid #485E5B;">
                    <div style="font-size:0.72rem; color:#9FB3B0;">WILAYAH A • PERINGKAT #{rank_a}</div>
                    <div style="font-size:1.15rem; font-weight:800; margin-top:0.2rem;">{row_a[col_wilayah]}</div>
                    <div style="font-size:0.78rem; color:#C8D6D4; margin-bottom:0.6rem;">{row_a[col_prov]}</div>
                    <span style="background:#D49B2A; color:#FFF; padding:0.2rem 0.6rem; border-radius:999px; font-size:0.71rem; font-weight:700;">
                        {row_a[label_col]}
                    </span>
                </div>
                <div style="background:#263533; padding:1rem; border-radius:14px; border:1px solid #485E5B;">
                    <div style="font-size:0.72rem; color:#9FB3B0;">WILAYAH B • PERINGKAT #{rank_b}</div>
                    <div style="font-size:1.15rem; font-weight:800; margin-top:0.2rem;">{row_b[col_wilayah]}</div>
                    <div style="font-size:0.78rem; color:#C8D6D4; margin-bottom:0.6rem;">{row_b[col_prov]}</div>
                    <span style="background:#465B58; color:#FFF; padding:0.2rem 0.6rem; border-radius:999px; font-size:0.71rem; font-weight:700;">
                        {row_b[label_col]}
                    </span>
                </div>
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.75rem; margin-top:0.9rem;">
                <div style="background:#263533; padding:0.8rem 1rem; border-radius:12px;">
                    <div style="font-size:0.72rem; color:#9FB3B0;">Selisih IPM (A vs B)</div>
                    <div style="font-size:1.3rem; font-weight:800; color:#EAB64D;">{row_a[col_ipm] - row_b[col_ipm]:+.2f} Poin</div>
                    <div style="font-size:0.75rem; color:#C8D6D4;">{row_a[col_ipm]:.2f} vs {row_b[col_ipm]:.2f}</div>
                </div>
                <div style="background:#263533; padding:0.8rem 1rem; border-radius:12px;">
                    <div style="font-size:0.72rem; color:#9FB3B0;">Selisih Pengeluaran / Kapita</div>
                    <div style="font-size:1.3rem; font-weight:800; color:#EAB64D;">Rp {row_a[col_peng] - row_b[col_peng]:+,.0f} rb</div>
                    <div style="font-size:0.75rem; color:#C8D6D4;">{row_a[col_peng]:,.0f} vs {row_b[col_peng]:,.0f}</div>
                </div>
                <div style="background:#263533; padding:0.8rem 1rem; border-radius:12px;">
                    <div style="font-size:0.72rem; color:#9FB3B0;">Harapan Lama Sekolah</div>
                    <div style="font-size:1.25rem; font-weight:800;">{row_a[col_hls]:.2f} vs {row_b[col_hls]:.2f} Thn</div>
                </div>
                <div style="background:#263533; padding:0.8rem 1rem; border-radius:12px;">
                    <div style="font-size:0.72rem; color:#9FB3B0;">Rata-rata Lama Sekolah</div>
                    <div style="font-size:1.25rem; font-weight:800;">{row_a[col_rls]:.2f} vs {row_b[col_rls]:.2f} Thn</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# 8. HALAMAN 3: EVALUASI KOMPARATIF 4 MODEL & UJI STATISTIK ANOVA
# ==============================================================================
elif menu == "Evaluasi Model & Statistik":
    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.markdown("<div class='section-eyebrow'>Matriks Evaluasi Validasi Internal Empat Algoritma</div>", unsafe_allow_html=True)
    st.dataframe(df_eval, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)

    col_g1, col_g2 = st.columns(2, gap="medium")
    with col_g1:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("<div class='section-eyebrow'>Perbandingan Silhouette Score (Semakin Tinggi Semakin Baik)</div>", unsafe_allow_html=True)
        fig_sil = px.bar(
            df_eval, x="Metode Clustering", y="Silhouette Score",
            color="Metode Clustering",
            color_discrete_sequence=["#364947", "#D49B2A", "#5C7A77", "#C85A53"],
            text_auto=True, height=310
        )
        fig_sil.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#F7FAFA")
        st.plotly_chart(fig_sil, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_g2:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("<div class='section-eyebrow'>Validasi Signifikansi One-Way ANOVA (K-Means)</div>", unsafe_allow_html=True)
        anova_rows = []
        for col in fitur:
            groups = [g[col].values for _, g in df.groupby("K-Means_Label")]
            f_stat, p_val = stats.f_oneway(*groups)
            anova_rows.append({
                "Indikator Multivariat": col,
                "F-Statistic": round(f_stat, 2),
                "p-value": f"{p_val:.4e}",
                "Status Hipotesis": "Signifikan (p < 0.001)" if p_val < 0.001 else "Tidak Signifikan"
            })
        st.dataframe(pd.DataFrame(anova_rows), use_container_width=True, height=310)
        st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# 9. HALAMAN 4: SIMULATOR KEBIJAKAN & RADAR CHART
# ==============================================================================
elif menu == "Simulator Kebijakan":
    c_in, c_out = st.columns([1.2, 1.3], gap="medium")

    with c_in:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("<div class='section-eyebrow'>Parameter Simulasi Intervensi Daerah</div>", unsafe_allow_html=True)
        st.markdown(
            "<p style='font-size:0.85rem; color:#5C6E6C; margin-bottom:1rem;'>"
            "Sesuaikan nilai keempat indikator di bawah ini untuk mensimulasikan pergeseran tipologi klaster "
            "berdasarkan model <b>K-Means (k=3)</b>."
            "</p>",
            unsafe_allow_html=True
        )

        in_ipm = st.slider("Indeks Pembangunan Manusia (IPM)", 40.0, 92.0, 74.5, 0.1)
        in_peng = st.slider("Pengeluaran per Kapita Disesuaikan (Ribu Rp)", 4500.0, 28000.0, 12200.0, 100.0)
        in_hls = st.slider("Harapan Lama Sekolah (Tahun)", 4.5, 18.5, 13.3, 0.1)
        in_rls = st.slider("Rata-rata Lama Sekolah (Tahun)", 2.0, 14.0, 9.0, 0.1)
        st.markdown('</div>', unsafe_allow_html=True)

    with c_out:
        sample_scaled = scaler.transform([[in_ipm, in_peng, in_hls, in_rls]])
        pred_idx = kmeans_model.predict(sample_scaled)[0]

        order = df.groupby("K-Means")[col_ipm].mean().sort_values(ascending=False).index
        mapping_sim = {
            order[0]: ("Klaster 1 — Maju (Tinggi)", "Daya beli masyarakat kuat, akses pendidikan tinggi merata, dan kualitas hidup unggul."),
            order[1]: ("Klaster 2 — Berkembang (Menengah)", "Fondasi pendidikan dasar memadai, namun membutuhkan akselerasi produktivitas ekonomi daerah."),
            order[2]: ("Klaster 3 — Tertinggal (Rendah)", "Wilayah prioritas utama intervensi infrastruktur pendidikan dasar dan penguatan daya beli.")
        }
        hasil_label, hasil_desc = mapping_sim[pred_idx]

        categories = ["IPM", "Pengeluaran", "HLS", "RLS"]
        sim_norm = [
            (in_ipm - df[col_ipm].min()) / (df[col_ipm].max() - df[col_ipm].min()) * 100,
            (in_peng - df[col_peng].min()) / (df[col_peng].max() - df[col_peng].min()) * 100,
            (in_hls - df[col_hls].min()) / (df[col_hls].max() - df[col_hls].min()) * 100,
            (in_rls - df[col_rls].min()) / (df[col_rls].max() - df[col_rls].min()) * 100,
        ]
        nat_norm = [
            (df[col_ipm].mean() - df[col_ipm].min()) / (df[col_ipm].max() - df[col_ipm].min()) * 100,
            (df[col_peng].mean() - df[col_peng].min()) / (df[col_peng].max() - df[col_peng].min()) * 100,
            (df[col_hls].mean() - df[col_hls].min()) / (df[col_hls].max() - df[col_hls].min()) * 100,
            (df[col_rls].mean() - df[col_rls].min()) / (df[col_rls].max() - df[col_rls].min()) * 100,
        ]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=sim_norm + [sim_norm[0]], theta=categories + [categories[0]],
            fill="toself", name="Skenario Simulasi",
            line_color="#D49B2A", fillcolor="rgba(212, 155, 42, 0.28)"
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=nat_norm + [nat_norm[0]], theta=categories + [categories[0]],
            fill="toself", name="Rerata Nasional 2026",
            line_color="#364947", fillcolor="rgba(54, 73, 71, 0.18)"
        ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100], showticklabels=False)),
            showlegend=True,
            height=245,
            margin=dict(l=30, r=30, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5)
        )

        st.markdown(f"""
        <div class="bento-dark" style="margin-bottom:1rem;">
            <div style="font-size:0.73rem; color:#EAB64D; font-weight:700; letter-spacing:0.06em; text-transform:uppercase;">
                Hasil Klasifikasi Simulasi
            </div>
            <div style="font-size:1.6rem; font-weight:800; margin:0.35rem 0;">{hasil_label}</div>
            <p style="font-size:0.86rem; color:#D5E2E0; line-height:1.55; margin:0;">{hasil_desc}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.markdown("<div class='section-eyebrow'>Profil Radar Skenario vs Rerata Nasional</div>", unsafe_allow_html=True)
        st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)