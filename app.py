from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from maritime_service import (
    INDONESIAN_PORTS,
    MS_TO_KNOT,
    build_vessel_recommendations,
    discover_available_models,
    fetch_offline_fallback_24h,
    fetch_open_meteo_24h,
    load_keras_model,
    predict_risk_window,
)

st.set_page_config(
    page_title="NAUTIKA - Peringatan Dini & Rekomendasi Pelayaran",
    layout="wide",
    initial_sidebar_state="expanded",
)

RISK_STYLES = {
    "Aman": {
        "bg": "#ECFDF5",
        "border": "#059669",
        "text": "#065F46",
        "hex": "#10B981",
        "summary": "Kondisi perairan diprediksi kondusif untuk 1 jam ke depan.",
    },
    "Waspada": {
        "bg": "#FFFBEB",
        "border": "#D97706",
        "text": "#92400E",
        "hex": "#F59E0B",
        "summary": "Potensi peningkatan gelombang atau angin terdeteksi untuk 1 jam ke depan.",
    },
    "Bahaya": {
        "bg": "#FEF2F2",
        "border": "#DC2626",
        "text": "#991B1B",
        "hex": "#EF4444",
        "summary": "Risiko tinggi terdeteksi untuk 1 jam ke depan. Prioritaskan keselamatan pelayaran.",
    },
}

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .risk-banner {
            padding: 1.1rem 1.35rem;
            border-radius: 0.65rem;
            border-left: 6px solid;
            margin-bottom: 1rem;
        }
        .risk-title {
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        .risk-sub {
            font-size: 0.95rem;
            margin: 0;
        }
        .meta-pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-right: 0.4rem;
            background-color: #E2E8F0;
            color: #1E293B;
        }
        .meta-pill-live {
            background-color: #DBEAFE;
            color: #1D4ED8;
        }
        .meta-pill-offline {
            background-color: #FEF3C7;
            color: #92400E;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model Deep Learning...")
def get_cached_model(model_path_str: str):
    return load_keras_model(Path(model_path_str))


@st.cache_data(ttl=600, show_spinner="Mengambil data cuaca laut 24 jam terakhir...")
def get_live_window(lat: float, lon: float):
    return fetch_open_meteo_24h(lat, lon)


@st.cache_data(show_spinner="Memuat data fallback ECMWF Indonesia...")
def get_offline_window(lat: float, lon: float, hour_idx: int):
    return fetch_offline_fallback_24h(lat, lon, hour_index=hour_idx)


def save_uploaded_keras_model(uploaded_file) -> Path:
    raw_bytes = uploaded_file.getvalue()
    digest = hashlib.md5(raw_bytes).hexdigest()[:10]
    tmp_dir = Path(tempfile.gettempdir()) / "maritime_uploaded_models"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = tmp_dir / f"{digest}_{uploaded_file.name}"
    if not out_path.exists():
        out_path.write_bytes(raw_bytes)
    return out_path


def make_probability_chart(probs: dict[str, float], tau_bahaya: float | None) -> go.Figure:
    labels = ["Aman", "Waspada", "Bahaya"]
    values = [probs[k] * 100.0 for k in labels]
    colors = [RISK_STYLES[k]["hex"] for k in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        )
    )
    if tau_bahaya is not None:
        fig.add_vline(
            x=tau_bahaya * 100.0,
            line_dash="dash",
            line_color="#991B1B",
            annotation_text=f"Threshold Bahaya ({tau_bahaya*100:.0f}%)",
            annotation_position="top right",
        )
    fig.update_layout(
        title="Distribusi Probabilitas Risiko (t+1)",
        xaxis_title="Probabilitas (%)",
        xaxis=dict(range=[0, 112]),
        yaxis=dict(autorange="reversed"),
        height=260,
        margin=dict(l=10, r=20, t=45, b=35),
    )
    return fig


def make_port_map(active_name: str, active_lat: float, active_lon: float, risk_label: str) -> go.Figure:
    other_lats = [p.lat for p in INDONESIAN_PORTS if p.name != active_name]
    other_lons = [p.lon for p in INDONESIAN_PORTS if p.name != active_name]
    other_names = [p.name for p in INDONESIAN_PORTS if p.name != active_name]

    fig = go.Figure()
    fig.add_trace(
        go.Scattermap(
            lat=other_lats,
            lon=other_lons,
            mode="markers",
            marker=dict(size=9, color="#64748B", opacity=0.75),
            text=other_names,
            hovertemplate="<b>%{text}</b><br>Lat: %{lat:.2f}, Lon: %{lon:.2f}<extra></extra>",
            name="Pelabuhan Lain",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=[active_lat],
            lon=[active_lon],
            mode="markers",
            marker=dict(size=16, color=RISK_STYLES[risk_label]["hex"]),
            text=[f"{active_name} ({risk_label})"],
            hovertemplate="<b>%{text}</b><br>Lat: %{lat:.2f}, Lon: %{lon:.2f}<extra></extra>",
            name="Titik Aktif",
        )
    )
    fig.update_layout(
        map=dict(
            style="open-street-map",
            center=dict(lat=active_lat, lon=active_lon),
            zoom=4.6,
        ),
        height=310,
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
    )
    return fig


def make_timeseries_chart(window_df: pd.DataFrame) -> go.Figure:
    times_wib = window_df["time_utc"].dt.tz_convert("Asia/Jakarta")
    wspd_kt = window_df["wspd"] * MS_TO_KNOT

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        subplot_titles=(
            "Tinggi Gelombang Signifikan - wvht (m)",
            "Kecepatan Angin - wspd (knot)",
            "Tekanan Permukaan Laut - pres (hPa)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=times_wib,
            y=window_df["wvht"],
            mode="lines+markers",
            name="wvht (m)",
            line=dict(color="#0284C7", width=2.5),
            marker=dict(size=5),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=1.25, line_dash="dot", line_color="#D97706", row=1, col=1)
    fig.add_hline(y=2.50, line_dash="dash", line_color="#DC2626", row=1, col=1)

    fig.add_trace(
        go.Scatter(
            x=times_wib,
            y=wspd_kt,
            mode="lines+markers",
            name="wspd (knot)",
            line=dict(color="#0F766E", width=2.5),
            marker=dict(size=5),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=15.0, line_dash="dot", line_color="#D97706", row=2, col=1)
    fig.add_hline(y=21.0, line_dash="dash", line_color="#DC2626", row=2, col=1)

    fig.add_trace(
        go.Scatter(
            x=times_wib,
            y=window_df["pres"],
            mode="lines+markers",
            name="pres (hPa)",
            line=dict(color="#4F46E5", width=2.5),
            marker=dict(size=5),
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        height=540,
        showlegend=False,
        margin=dict(l=15, r=15, t=35, b=20),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="Waktu (WIB)", row=3, col=1)
    return fig


def main():
    st.title("NAUTIKA - Sistem Peringatan Dini & Rekomendasi Kelayakan Pelayaran")
    st.caption(
        "Prediksi risiko kondisi pelayaran 1 jam ke depan (t+1) berbasis 1D-CNN "
        "dengan input deret waktu 24 jam (wvht, wspd, pres) dari Open-Meteo Marine & Weather API."
    )

    # Sidebar
    with st.sidebar:
        st.header("Konfigurasi Prediksi")

        data_mode = st.radio(
            "Sumber Data 24 Jam",
            options=[
                "Live Open-Meteo API (auto fallback offline)",
                "Offline - Dataset ECMWF Indonesia Jan 2026",
            ],
            index=0,
        )

        st.subheader("Lokasi Perairan")
        use_custom_coords = st.checkbox("Gunakan koordinat kustom (lat/lon)", value=False)
        if not use_custom_coords:
            port_names = [p.name for p in INDONESIAN_PORTS]
            selected_port_name = st.selectbox("Pilih Pelabuhan / Lintasan", port_names, index=3)
            port = next(p for p in INDONESIAN_PORTS if p.name == selected_port_name)
            lat, lon = port.lat, port.lon
            location_label = port.name
            location_note = f"{port.region} - {port.note}"
        else:
            lat = st.number_input("Latitude (-12.0 s/d 6.0)", value=-8.95, min_value=-60.0, max_value=60.0, step=0.1)
            lon = st.number_input("Longitude (95.0 s/d 141.0)", value=115.25, min_value=-180.0, max_value=180.0, step=0.1)
            location_label = f"Koordinat Kustom ({lat:.2f}, {lon:.2f})"
            location_note = "Pastikan titik berada di perairan lepas agar grid gelombang laut tersedia."

        offline_hour_idx = 360
        if data_mode.startswith("Offline"):
            offline_hour_idx = st.slider(
                "Jam simulasi (Januari 2026, jam ke-)",
                min_value=24,
                max_value=743,
                value=360,
                step=1,
            )

        st.divider()
        st.subheader("Model & Keselamatan")

        available_models = discover_available_models()
        uploaded_model_file = st.file_uploader(
            "Opsional: Upload model .keras (mis. exp3_indonesia_best.keras)",
            type=["keras"],
        )

        if uploaded_model_file is not None:
            model_path = save_uploaded_keras_model(uploaded_model_file)
            active_model_name = f"Uploaded: {uploaded_model_file.name}"
        else:
            if not available_models:
                st.error("Tidak ada model lokal ditemukan. Pastikan folder exp2_model/ ada atau upload file .keras.")
                st.stop()
            active_model_name = st.selectbox("Pilih Model Lokal", list(available_models.keys()), index=0)
            model_path = available_models[active_model_name]

        use_safety_threshold = st.checkbox(
            "Aktifkan threshold konservatif Bahaya",
            value=True,
            help="Menaikkan status menjadi Bahaya jika P(Bahaya) >= threshold untuk mengurangi risiko false negative.",
        )
        tau_bahaya = (
            st.slider(
                "Threshold P(Bahaya)",
                min_value=0.15,
                max_value=0.60,
                value=0.35,
                step=0.05,
            )
            if use_safety_threshold
            else None
        )

        if st.button("Muat Ulang Data Live", width="stretch"):
            get_live_window.clear()
            st.rerun()

    # Load model
    try:
        model = get_cached_model(str(model_path))
    except Exception as exc:
        st.error(f"Gagal memuat model ({active_model_name}): {exc}")
        st.stop()

    # Fetch 24h data (Live with graceful offline fallback)
    fallback_notice = None
    if data_mode.startswith("Live"):
        try:
            window_df, meta = get_live_window(lat, lon)
        except Exception as exc:
            fallback_notice = (
                f"Pengambilan data Live Open-Meteo gagal ({exc}). "
                "Aplikasi otomatis beralih ke dataset lokal ECMWF Indonesia Jan 2026."
            )
            window_df, meta = get_offline_window(lat, lon, offline_hour_idx)
    else:
        window_df, meta = get_offline_window(lat, lon, offline_hour_idx)

    # Inference & recommendations
    pred = predict_risk_window(model, window_df, tau_bahaya=tau_bahaya)
    recommendations = build_vessel_recommendations(pred)

    # Metadata bar
    target_wib = meta["target_time_utc"].tz_convert("Asia/Jakarta")
    pill_class = "meta-pill-live" if meta["is_live"] else "meta-pill-offline"
    source_tag = "LIVE OPEN-METEO" if meta["is_live"] else "OFFLINE FALLBACK (ECMWF JAN 2026)"

    st.markdown(
        f"""
        <div style="margin-bottom: 0.75rem;">
            <span class="meta-pill {pill_class}">{source_tag}</span>
            <span class="meta-pill">Model: {active_model_name}</span>
            <span class="meta-pill">Grid Terpakai: {meta['resolved_lat']:.2f}, {meta['resolved_lon']:.2f}</span>
            <span class="meta-pill">Target Prediksi (t+1): {target_wib.strftime('%d %b %Y %H:%M WIB')}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if fallback_notice:
        st.warning(fallback_notice)

    st.markdown(f"**Lokasi:** {location_label}  \n{location_note}")

    # Main Risk Banner
    risk_label = pred["pred_label"]
    style = RISK_STYLES[risk_label]
    escalation_note = ""
    if pred["escalated_by_threshold"]:
        escalation_note = (
            f" (Dinaikkan dari {pred['argmax_label']} ke Bahaya karena "
            f"P(Bahaya) = {pred['probs']['Bahaya']*100:.1f}% >= {tau_bahaya*100:.0f}%)"
        )

    st.markdown(
        f"""
        <div class="risk-banner" style="background-color: {style['bg']}; border-left-color: {style['border']}; color: {style['text']};">
            <div class="risk-title">Prediksi Risiko Pelayaran (t+1): {risk_label.upper()}</div>
            <p class="risk-sub">
                {style['summary']} Status BMKG jam terakhir (t): <b>{pred['current_bmkg_label']}</b>.{escalation_note}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI Metrics
    feats = pred["latest_features"]
    delta_wv = float(window_df["wvht"].iloc[-1] - window_df["wvht"].iloc[-4])
    delta_kt = float((window_df["wspd"].iloc[-1] - window_df["wspd"].iloc[-4]) * MS_TO_KNOT)
    delta_pr = float(window_df["pres"].iloc[-1] - window_df["pres"].iloc[-4])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Tinggi Gelombang Terakhir",
        f"{feats['wvht']:.2f} m",
        f"{delta_wv:+.2f} m (3 jam)",
    )
    c2.metric(
        "Kecepatan Angin Terakhir",
        f"{feats['wspd_kt']:.1f} knot",
        f"{delta_kt:+.1f} knot (3 jam)",
        help=f"Setara {feats['wspd_ms']:.2f} m/s",
    )
    c3.metric(
        "Tekanan Udara (MSL)",
        f"{feats['pres']:.1f} hPa",
        f"{delta_pr:+.1f} hPa (3 jam)",
    )
    c4.metric(
        f"Keyakinan Kelas {risk_label}",
        f"{pred['probs'][risk_label]*100:.1f}%",
        f"P(Bahaya): {pred['probs']['Bahaya']*100:.1f}%",
    )

    # Middle section: Probabilities + Map vs Vessel Recommendations
    col_left, col_right = st.columns([1.05, 1.25], gap="large")

    with col_left:
        st.plotly_chart(
            make_probability_chart(pred["probs"], tau_bahaya),
            width="stretch",
        )
        st.subheader("Peta Lokasi Titik Perairan")
        st.plotly_chart(
            make_port_map(location_label, meta["resolved_lat"], meta["resolved_lon"], risk_label),
            width="stretch",
        )

    with col_right:
        st.subheader("Rekomendasi Kelayakan Berlayar per Jenis Kapal")
        st.caption(
            "Layer rekomendasi menerjemahkan prediksi probabilitas model Deep Learning "
            "dan pembacaan terakhir ke 4 kategori kapal berdasarkan ambang keselamatan BMKG."
        )
        rec_df = pd.DataFrame(recommendations)
        st.dataframe(
            rec_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Jenis Kapal": st.column_config.TextColumn(width="medium"),
                "Ambang BMKG": st.column_config.TextColumn(width="medium"),
                "Rekomendasi": st.column_config.TextColumn(width="small"),
                "Keterangan Operasional": st.column_config.TextColumn(width="large"),
            },
        )

        # Reference t+1 comparison if available
        ref_next = meta.get("next_hour_ref")
        if ref_next is not None:
            ref_label = ["Aman", "Waspada", "Bahaya"][ref_next["bmkg_class"]]
            ref_title = (
                "Referensi Prakiraan Numerik Open-Meteo (t+1)"
                if meta["is_live"]
                else "Ground Truth ECMWF (t+1)"
            )
            with st.container(border=True):
                st.markdown(f"**{ref_title}**")
                rc1, rc2, rc3, rc4 = st.columns(4)
                rc1.metric("Kelas Referensi", ref_label)
                rc2.metric("wvht (t+1)", f"{ref_next['wvht']:.2f} m")
                rc3.metric("wspd (t+1)", f"{ref_next['wspd']*MS_TO_KNOT:.1f} kt")
                rc4.metric("pres (t+1)", f"{ref_next['pres']:.1f} hPa")

    # 24-hour input trend section
    st.divider()
    st.subheader("Profil Input Model: Deret Waktu 24 Jam Terakhir")
    st.caption(
        "Garis putus-putus kuning menandakan ambang Waspada BMKG (1,25 m / 15 knot) "
        "dan garis putus-putus merah menandakan ambang Bahaya BMKG (2,50 m / 21 knot)."
    )
    st.plotly_chart(make_timeseries_chart(window_df), width="stretch")

    # Data table and honest technical notes
    with st.expander("Lihat Data Mentah 24 Jam (Input Model) & Unduh CSV"):
        export_df = window_df.copy()
        export_df["time_wib"] = export_df["time_utc"].dt.tz_convert("Asia/Jakarta").dt.strftime("%Y-%m-%d %H:%M")
        export_df["wspd_knot"] = (export_df["wspd"] * MS_TO_KNOT).round(2)
        display_cols = ["time_wib", "wvht", "wspd", "wspd_knot", "pres"]
        st.dataframe(export_df[display_cols], width="stretch", hide_index=True)
        csv_bytes = export_df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh Data 24 Jam (CSV)",
            data=csv_bytes,
            file_name="window_24h_maritime.csv",
            mime="text/csv",
        )

    with st.expander("Catatan Metodologi & Keterbatasan Prototipe"):
        st.markdown(
            """
            - **Arsitektur & Skala Fitur**: Model menerima input `(24, 3)` berupa 24 jam berturut-turut untuk `wvht` (m), `wspd` (m/s), dan `pres` (hPa), yang dinormalisasi menggunakan `RobustScaler` dari data training NOAA NDBC.
            - **Domain Shift**: Model default (`exp2_model`) dilatih pada data buoy NOAA NDBC. Ketika menerima input dari Open-Meteo Marine/Weather (model numerik global) atau ECMWF Indonesia, terdapat perbedaan distribusi (*domain shift*). Anda dapat mengunggah model hasil fine-tuning Indonesia (`exp3_indonesia_best.keras`) pada panel kiri untuk evaluasi yang lebih terkalibrasi.
            - **Peran Deep Learning vs Rule Layer**: Model Deep Learning memprediksi probabilitas risiko `t+1` (3 kelas BMKG), sedangkan tabel rekomendasi per jenis kapal menerjemahkan output tersebut ke panduan operasional berdasarkan ambang keselamatan maritim BMKG.
            - **Disclaimer**: Aplikasi ini merupakan prototipe akademik untuk proyek mata kuliah Deep Learning dan tidak menggantikan informasi resmi BMKG maupun izin berlayar syahbandar.
            """
        )


if __name__ == "__main__":
    main()
