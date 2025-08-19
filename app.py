# ==============================
# EEG Signal Analyzer (Single-file)
# Upload/File Lokal/Realtime File
# ==============================

# --- harus di paling awal ---
import streamlit as st
st.set_page_config(page_title="EEG Signal Analyzer", layout="wide")

# --- imports utama ---
import os
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# fungsi backend milikmu (jangan diubah)
from backend import (
    compute_dominant_bands_wavelet as compute_dominant_bands,
    get_channel_positions,
    load_eeg
)

# =============== Helpers ===============

TIME_CANDIDATES = ["t", "time", "timestamp", "Time", "Timestamp"]

def detect_time_and_channels(df: pd.DataFrame, fs_fallback: int = 256):
    """Deteksi kolom waktu & channel numerik, serta sampling rate.
       Return: (t: np.ndarray, channels: List[str], sr: int)"""
    time_col = None
    for c in TIME_CANDIDATES:
        if c in df.columns:
            time_col = c
            break

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    channels = [c for c in numeric_cols if c != time_col]

    if time_col is None:
        sr = fs_fallback
        t = np.arange(len(df)) / float(sr)
    else:
        t = df[time_col].to_numpy()
        if len(t) > 1:
            dt = np.diff(t)
            dt = dt[np.isfinite(dt)]
            sr = int(round(1.0 / np.median(dt))) if len(dt) else fs_fallback
        else:
            sr = fs_fallback
    return t, channels, sr

def plot_timeseries(t: np.ndarray, data: pd.DataFrame, channels):
    fig = go.Figure()
    for ch in channels:
        fig.add_trace(go.Scatter(x=t, y=data[ch].to_numpy(), mode="lines", name=ch))
    fig.update_layout(
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (µV)",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    return fig

def to_data_dict(df: pd.DataFrame, channels):
    """Ubah window DataFrame → dict {channel: np.ndarray} untuk dipakai compute_dominant_bands()."""
    return {ch: df[ch].to_numpy() for ch in channels if ch in df.columns}

# =============== UI Atas ===============

st.title("EEG Signal Analyzer")
st.caption("Neural Activity Monitor")

# Panel mode sumber data
mode = st.radio("Pilih sumber data EEG:", ["Upload File", "File Lokal", "Realtime File"], horizontal=True)

# Variabel kerja serbaguna untuk bagian bawah (tabs)
current_df = None         # DataFrame window/seluruh data yang aktif ditampilkan
current_t = None          # vektor waktu
current_channels = None   # daftar channel aktif
current_sr = None         # sampling rate

# ============= Mode 1: Upload File =============
if mode == "Upload File":
    uploaded_file = st.file_uploader("Upload EEG CSV", type=["csv"])
    if uploaded_file is not None:
        # load_eeg: fungsi kamu sendiri
        current_df, current_channels = load_eeg(uploaded_file)
        st.success("EEG file berhasil dimuat dari uploader!")
        current_t, channels_auto, current_sr = detect_time_and_channels(current_df)
        # jika load_eeg sudah menentukan channel, gunakan itu; kalau tidak, pakai auto
        if not current_channels: current_channels = channels_auto
    else:
        st.warning("Silakan upload file CSV terlebih dahulu.")

# ============= Mode 2: File Lokal =============
elif mode == "File Lokal":
    local_path = "/Users/anabela/Downloads/eeg-ui/dataset.csv"  # pathmu
    if os.path.exists(local_path):
        current_df, current_channels = load_eeg(local_path)
        st.info(f"EEG file dimuat dari path lokal: {local_path}")
        current_t, channels_auto, current_sr = detect_time_and_channels(current_df)
        if not current_channels: current_channels = channels_auto
    else:
        st.error(f"File tidak ditemukan di path: {local_path}")

# ============= Mode 3: Realtime File =============
else:
    st.subheader("⚡ Realtime dari CSV yang terus bertambah")
    col_rt = st.columns(3)
    realtime_path = st.text_input("Path file realtime (CSV)", value="/Users/anabela/Downloads/eeg-ui/dataset.csv")
    win_sec = col_rt[0].slider("Jendela (detik)", 1, 60, 10)
    poll_ms = col_rt[1].number_input("Interval update (ms)", 50, 5000, 250, 50)
    fs_hint = col_rt[2].number_input("Sampling rate (hint)", 1, 4000, 256,
                                     help="Dipakai jika CSV tidak punya kolom waktu.")

    c1, c2 = st.columns(2)
    if "rf_run" not in st.session_state: st.session_state.rf_run = False
    if c1.button("▶️ Start"):
        st.session_state.rf_run = True
    if c2.button("⏹️ Stop"):
        st.session_state.rf_run = False

    info_ph = st.empty()
    chart_ph = st.empty()
    preview_ph = st.empty()

    if not os.path.exists(realtime_path):
        st.error(f"File realtime tidak ditemukan: {realtime_path}")
    else:
        # loop realtime
        while st.session_state.get("rf_run", False):
            try:
                df_all, _ = load_eeg(realtime_path)  # gunakan loader milikmu
            except Exception as e:
                st.error(f"Gagal membaca file: {e}")
                time.sleep(poll_ms/1000.0)
                continue

            t_all, ch_auto, sr = detect_time_and_channels(df_all, fs_hint)
            chs = ch_auto
            # pilih window terakhir
            if len(t_all) == 0 or len(df_all) == 0 or len(chs) == 0:
                time.sleep(poll_ms/1000.0)
                continue

            # ambil window terakhir berdasarkan waktu (jika ada), fallback berdasarkan sampel
            if len(t_all) > 1:
                t_end = t_all[-1]
                t_start = t_end - win_sec
                mask = t_all >= t_start
                df_win = df_all.loc[mask, chs]
                t_win = t_all[mask]
            else:
                n = min(len(df_all), int(win_sec * sr))
                df_win = df_all[chs].iloc[-n:]
                t_win = t_all[-n:]

            # simpan ke variabel global bagian bawah (tabs)
            current_df = df_win.copy()
            current_t = np.array(t_win)
            current_channels = chs
            current_sr = sr

            # pilih channel untuk display
            channel_sel = st.multiselect(
                "Pilih channel untuk ditampilkan",
                options=current_channels,
                default=current_channels[: min(8, len(current_channels))],
                key="rt_sel",
            )
            if len(channel_sel) == 0:
                channel_sel = current_channels[: min(8, len(current_channels))]

            # plot
            fig = plot_timeseries(current_t, current_df, channel_sel)
            chart_ph.plotly_chart(fig, use_container_width=True)
            info_ph.info(f"fs={current_sr} Hz • channels={len(current_channels)} • buffer={len(current_t)} pts • window={win_sec}s")
            with preview_ph.container():
                st.caption("Preview data terakhir")
                st.dataframe(current_df.tail(5))

            time.sleep(poll_ms/1000.0)

        if not st.session_state.get("rf_run", False):
            st.caption("Status: berhenti. Klik **Start** untuk mulai polling realtime.")

# ============= Stop bila belum ada data =============
if current_df is None or current_t is None or current_channels is None:
    st.stop()

# ============= Sidebar umum =============
st.sidebar.header("Control Panel")
# untuk mode non-realtime (upload/lokal), sediakan pilihan channel & window
if mode in ["Upload File", "File Lokal"]:
    default_ch = current_channels[: min(8, len(current_channels))]
    channels_to_show = st.sidebar.multiselect("Channels to Display", current_channels, default=default_ch)
    # window hanya untuk visual (ambil semua karena statis)
    win_label = st.sidebar.selectbox("Time Window (visual)", ["All", "10s", "30s", "60s"], index=0)

    # jika ingin terapkan window visual di non-realtime
    if win_label != "All":
        try:
            sec = int(win_label.replace("s",""))
            if len(current_t) > 1:
                t_end = current_t[-1]
                t_start = t_end - sec
                mask = current_t >= t_start
                vis_t = current_t[mask]
                vis_df = current_df.loc[current_df.index[mask], channels_to_show]
            else:
                n = min(len(current_df), int(sec * current_sr))
                vis_t = current_t[-n:]
                vis_df = current_df[channels_to_show].iloc[-n:]
        except Exception:
            vis_t = current_t
            vis_df = current_df[channels_to_show]
    else:
        vis_t = current_t
        vis_df = current_df[channels_to_show] if len(current_channels) else current_df

else:
    # di realtime, gunakan state yang sudah dibangun di atas
    channels_to_show = st.session_state.get("rt_sel", current_channels)
    vis_t = current_t
    vis_df = current_df[channels_to_show] if channels_to_show else current_df

# ============= Tabs =============
tab1, tab2, tab3 = st.tabs(["Multi-channel Signals", "Analysis", "Summary"])

# TAB 1: Multi-channel plot
with tab1:
    st.subheader("Multi-Channel EEG Signals")
    fig = plot_timeseries(vis_t, vis_df, channels_to_show if channels_to_show else vis_df.columns)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Linear EEG Diagram (Sample)")
    sample_chs = [c for c in ["Fp1","Fp2","F3"] if c in vis_df.columns]
    if len(sample_chs) >= 1:
        st.line_chart(vis_df[sample_chs], height=200)
    else:
        st.info("Channel contoh (Fp1/Fp2/F3) tidak ditemukan di data.")

# TAB 2: Analysis
with tab2:
    colA, colB = st.columns(2)

    with colA:
        st.markdown("### EEG Scalp Topography")
        # siapkan data dict untuk fungsi backend
        data_dict = to_data_dict(current_df, current_channels)
        try:
            dom_bands = compute_dominant_bands(data_dict, current_channels)
            pos = get_channel_positions()
            df_topo = pd.DataFrame({
                "channel": list(dom_bands.keys()),
                "band": list(dom_bands.values()),
                "x": [pos.get(ch.upper(), (None, None))[0] for ch in dom_bands.keys()],
                "y": [pos.get(ch.upper(), (None, None))[1] for ch in dom_bands.keys()],
            }).dropna(subset=["x","y"])

            import plotly.express as px
            fig_topo = px.scatter(
                df_topo, x="x", y="y", color="band", text="channel",
                color_discrete_map={
                    'Delta':'blue','Theta':'purple','Alpha':'green',
                    'Beta':'orange','Gamma':'red','High Gamma':'black'
                },
                size=[20]*len(df_topo), size_max=20
            )
            fig_topo.update_layout(
                title="Topography: Dominant Band per Channel",
                xaxis=dict(showgrid=False, zeroline=False, visible=False),
                yaxis=dict(showgrid=False, zeroline=False, visible=False),
                height=420, plot_bgcolor="white",
            )
            st.plotly_chart(fig_topo, use_container_width=True)
        except Exception as e:
            st.warning(f"Gagal menghitung topografi: {e}")

    with colB:
        st.markdown("### Average EEG Power per Channel")
        try:
            power_dict = {ch: float(np.mean(np.abs(current_df[ch].to_numpy())**2)) for ch in current_channels}
            st.bar_chart(power_dict, height=300)
        except Exception as e:
            st.warning(f"Gagal menghitung power: {e}")

# TAB 3: Summary
with tab3:
    st.markdown("### Session Summary")
    st.metric("Total Channels", len(current_channels))
    st.metric("Sampling Rate (Hz)", current_sr if current_sr else "-")
    st.metric("Mode", mode)
    st.success("EEG stream running.")
