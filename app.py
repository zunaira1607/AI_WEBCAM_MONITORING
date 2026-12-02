import sys
import cv2
import time
import threading
import streamlit as st
import pandas as pd
import altair as alt

from pathlib import Path
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DATA_FILE = PROJECT_DIR / "data" / "events.csv"

ALERT_THRESHOLD = 40  # percent, matches ViolenceDetector(threshold=0.40)

st.set_page_config(
    page_title="SafeVision AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. DASHBOARD DESIGN SYSTEM
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #070b14;
    --bg-soft: #0c1322;
    --surface: #111a2e;
    --surface-2: #16213a;
    --border: #22314f;
    --border-soft: #1a2640;
    --text: #e8eefc;
    --text-muted: #8fa0c2;
    --text-dim: #62729a;
    --accent: #3b82f6;
    --accent-2: #22d3ee;
    --success: #10b981;
    --warning: #f59e0b;
    --danger: #ef4444;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
}

.stApp {
    background:
        radial-gradient(1100px 500px at 85% -10%, rgba(59,130,246,0.14), transparent 60%),
        radial-gradient(800px 400px at -5% 10%, rgba(34,211,238,0.07), transparent 60%),
        var(--bg);
    color: var(--text);
}

/* Streamlit chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.block-container {
    max-width: 1400px;
    padding-top: 1.6rem;
    padding-bottom: 2rem;
}

h1, h2, h3, h4, label, p, span, li { color: var(--text); }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c1322 0%, #090f1c 100%);
    border-right: 1px solid var(--border-soft);
}

[data-testid="stSidebar"] * { color: var(--text); }

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 6px 2px 4px 2px;
}

.brand-logo {
    width: 42px; height: 42px;
    border-radius: 12px;
    background: linear-gradient(135deg, #3b82f6, #22d3ee);
    display: flex; align-items: center; justify-content: center;
    font-size: 22px;
    box-shadow: 0 6px 20px rgba(59,130,246,0.35);
}

.brand-name {
    font-size: 19px; font-weight: 800; letter-spacing: 0.4px;
    color: var(--text);
    line-height: 1.1;
}

.brand-tag {
    font-size: 10.5px; font-weight: 600; letter-spacing: 1.4px;
    color: var(--text-dim);
    text-transform: uppercase;
}

.side-label {
    font-size: 11px; font-weight: 700; letter-spacing: 1.4px;
    color: var(--text-dim);
    text-transform: uppercase;
    margin: 6px 0 10px 2px;
}

[data-testid="stSidebar"] div[role="radiogroup"] { gap: 6px; }

[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 10px 12px;
    transition: all .15s ease;
    width: 100%;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: var(--surface);
    border-color: var(--border-soft);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(90deg, rgba(59,130,246,0.22), rgba(59,130,246,0.05));
    border-color: rgba(59,130,246,0.5);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }

[data-testid="stSidebar"] div[role="radiogroup"] p {
    font-size: 14px; font-weight: 600;
}

.sys-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 9px 12px;
    background: var(--surface);
    border: 1px solid var(--border-soft);
    border-radius: 10px;
    margin-bottom: 8px;
    font-size: 12.5px;
}

.sys-key { color: var(--text-muted); font-weight: 500; }
.sys-val { color: var(--text); font-weight: 700; }

.dot {
    display: inline-block; width: 8px; height: 8px; border-radius: 50%;
    background: var(--success);
    box-shadow: 0 0 0 0 rgba(16,185,129,0.6);
    animation: pulse 2s infinite;
    margin-right: 7px;
}

@keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(16,185,129,0.55); }
    70%  { box-shadow: 0 0 0 8px rgba(16,185,129,0); }
    100% { box-shadow: 0 0 0 0 rgba(16,185,129,0); }
}

/* ---------- Page header ---------- */
.page-header {
    display: flex; align-items: flex-end; justify-content: space-between;
    padding: 4px 0 18px 0;
    margin-bottom: 22px;
    border-bottom: 1px solid var(--border-soft);
}

.page-title {
    font-size: 30px; font-weight: 800; letter-spacing: -0.4px;
    color: var(--text);
    line-height: 1.15;
}

.page-title span {
    background: linear-gradient(90deg, #60a5fa, #22d3ee);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

.page-sub {
    color: var(--text-muted);
    font-size: 14px; font-weight: 500;
    margin-top: 6px;
}

.pill {
    display: inline-flex; align-items: center;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 12px; font-weight: 700; letter-spacing: 0.6px;
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(16,185,129,0.4);
    color: #34d399;
    white-space: nowrap;
}

/* ---------- Section titles ---------- */
.section-heading {
    display: flex; align-items: center; gap: 10px;
    font-size: 13px; font-weight: 700; letter-spacing: 1.5px;
    color: var(--text-muted);
    text-transform: uppercase;
    margin: 30px 0 14px 0;
}

.section-heading::before {
    content: "";
    width: 4px; height: 16px; border-radius: 2px;
    background: linear-gradient(180deg, #3b82f6, #22d3ee);
}

/* ---------- Metric cards ---------- */
.metric-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(160deg, var(--surface-2), var(--surface));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 22px;
    min-height: 140px;
    transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease;
}

.metric-card:hover {
    transform: translateY(-3px);
    border-color: rgba(59,130,246,0.6);
    box-shadow: 0 12px 30px rgba(0,0,0,0.35);
}

.metric-card::after {
    content: "";
    position: absolute; left: 0; top: 0; right: 0; height: 3px;
    background: var(--card-accent, #3b82f6);
}

.metric-top {
    display: flex; align-items: center; justify-content: space-between;
}

.metric-label {
    color: var(--text-muted);
    font-size: 11.5px; font-weight: 700; letter-spacing: 1.2px;
    text-transform: uppercase;
}

.metric-icon {
    width: 34px; height: 34px; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 17px;
    background: rgba(255,255,255,0.05);
    border: 1px solid var(--border);
}

.metric-value {
    color: var(--text);
    font-size: 34px; font-weight: 800; letter-spacing: -0.5px;
    margin-top: 14px;
    line-height: 1.1;
}

.metric-bar {
    height: 5px; border-radius: 3px;
    background: rgba(255,255,255,0.07);
    margin-top: 14px; overflow: hidden;
}

.metric-bar > div {
    height: 100%; border-radius: 3px;
    background: var(--card-accent, #3b82f6);
}

.metric-note {
    color: var(--text-dim);
    font-size: 12px; font-weight: 500;
    margin-top: 12px;
}

/* ---------- Panels ---------- */
.panel {
    background: linear-gradient(160deg, var(--surface-2), var(--surface));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 22px;
}

.panel-title {
    font-size: 15px; font-weight: 700; color: var(--text);
    margin-bottom: 4px;
}

.panel-sub {
    font-size: 12.5px; color: var(--text-muted); font-weight: 500;
}

.status-box {
    display: flex; align-items: center; gap: 16px;
    background: linear-gradient(90deg, rgba(16,185,129,0.14), rgba(16,185,129,0.03));
    border: 1px solid rgba(16,185,129,0.4);
    padding: 18px 22px;
    border-radius: 14px;
}

.status-box .icon {
    font-size: 26px;
}

.status-box .title { font-weight: 700; font-size: 15px; color: #6ee7b7; }
.status-box .desc  { font-size: 13px; color: var(--text-muted); margin-top: 2px; font-weight: 500; }

.notice {
    background: rgba(245,158,11,0.09);
    border: 1px solid rgba(245,158,11,0.35);
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 13px; font-weight: 500;
    color: #fcd34d;
    margin-bottom: 16px;
}

.disclaimer {
    background: rgba(59,130,246,0.08);
    border: 1px solid rgba(59,130,246,0.3);
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 12.5px; font-weight: 500;
    color: #93c5fd;
    margin-top: 16px;
}

/* ---------- Live score panel ---------- */
.score-row { margin-bottom: 18px; }

.score-head {
    display: flex; justify-content: space-between; align-items: baseline;
    margin-bottom: 8px;
}

.score-name {
    font-size: 11.5px; font-weight: 700; letter-spacing: 1.2px;
    color: var(--text-muted); text-transform: uppercase;
}

.score-num {
    font-size: 28px; font-weight: 800; letter-spacing: -0.5px;
}

.score-track {
    height: 8px; border-radius: 4px;
    background: rgba(255,255,255,0.07);
    overflow: hidden;
}

.score-fill { height: 100%; border-radius: 4px; }

.verdict {
    border-radius: 12px; padding: 14px 16px;
    font-size: 13.5px; font-weight: 600;
    margin-top: 6px;
}

.verdict.alert {
    background: rgba(239,68,68,0.12);
    border: 1px solid rgba(239,68,68,0.5);
    color: #fca5a5;
}

.verdict.safe {
    background: rgba(16,185,129,0.1);
    border: 1px solid rgba(16,185,129,0.4);
    color: #6ee7b7;
}

.kv {
    display: flex; justify-content: space-between;
    padding: 10px 0;
    border-bottom: 1px solid var(--border-soft);
    font-size: 13px;
}

.kv:last-child { border-bottom: none; }
.kv .k { color: var(--text-muted); font-weight: 500; }
.kv .v { color: var(--text); font-weight: 700; }

/* ---------- Streamlit widgets ---------- */
.stButton button, .stDownloadButton button {
    background: linear-gradient(135deg, #2563eb, #3b82f6);
    color: #fff;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
    transition: all .15s ease;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: linear-gradient(135deg, #3b82f6, #60a5fa);
    color: #fff;
    border-color: rgba(255,255,255,0.2);
    transform: translateY(-1px);
    box-shadow: 0 8px 20px rgba(59,130,246,0.35);
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
}

[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 16px;
}

[data-testid="stAlert"] { border-radius: 12px; }

[data-testid="stVideo"], video {
    border-radius: 14px;
}

div[data-testid="stVerticalBlock"] iframe { border-radius: 14px; }

hr { border-color: var(--border-soft) !important; }

.footer {
    color: var(--text-dim);
    text-align: center;
    font-size: 11.5px; font-weight: 600; letter-spacing: 1.4px;
    padding-top: 40px;
    text-transform: uppercase;
}

.chip-row { display: flex; gap: 10px; flex-wrap: wrap; margin: 4px 0 18px 0; }

.chip {
    padding: 6px 12px; border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border);
    font-size: 12px; font-weight: 600; color: var(--text-muted);
}

.tech-grid { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; }

.tech-chip {
    padding: 8px 14px; border-radius: 10px;
    background: rgba(59,130,246,0.1);
    border: 1px solid rgba(59,130,246,0.3);
    color: #93c5fd; font-size: 13px; font-weight: 600;
}

.feature-list { margin: 8px 0 0 0; padding: 0; list-style: none; }

.feature-list li {
    padding: 9px 0 9px 26px;
    position: relative;
    font-size: 13.5px; color: var(--text);
    border-bottom: 1px solid var(--border-soft);
    font-weight: 500;
}

.feature-list li:last-child { border-bottom: none; }

.feature-list li::before {
    content: "✓";
    position: absolute; left: 0;
    color: var(--success); font-weight: 800;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. UI HELPERS
# ==================================================

def section(title):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def page_header(title_html, subtitle, pill="● SYSTEM ONLINE"):
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <div class="page-title">{title_html}</div>
                <div class="page-sub">{subtitle}</div>
            </div>
            <div class="pill">{pill}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, icon, accent, progress=None, note=None):
    bar = ""
    if progress is not None:
        width = max(0, min(100, progress))
        bar = f'<div class="metric-bar"><div style="width:{width}%"></div></div>'

    note_html = f'<div class="metric-note">{note}</div>' if note else ""

    st.markdown(
        f"""
        <div class="metric-card" style="--card-accent:{accent}">
            <div class="metric-top">
                <div class="metric-label">{label}</div>
                <div class="metric-icon">{icon}</div>
            </div>
            <div class="metric-value">{value}</div>
            {bar}
            {note_html}
        </div>
        """,
        unsafe_allow_html=True
    )


def score_bar(label, value, color):
    st.markdown(
        f"""
        <div class="score-row">
            <div class="score-head">
                <div class="score-name">{label}</div>
                <div class="score-num" style="color:{color}">{value:.2f}%</div>
            </div>
            <div class="score-track">
                <div class="score-fill"
                     style="width:{max(0, min(100, value))}%; background:{color}">
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 4. EVENT HISTORY
# ==================================================

def load_events():

    if not DATA_FILE.exists():
        return pd.DataFrame()

    try:

        df = pd.read_csv(DATA_FILE)

        required = [
            "Timestamp",
            "Event",
            "Prediction",
            "Violence Score",
            "Non-Violence Score"
        ]

        if not all(column in df.columns for column in required):
            return pd.DataFrame()

        df["Timestamp"] = pd.to_datetime(
            df["Timestamp"], errors="coerce"
        )

        df["Violence Score"] = pd.to_numeric(
            df["Violence Score"], errors="coerce"
        )

        df["Non-Violence Score"] = pd.to_numeric(
            df["Non-Violence Score"], errors="coerce"
        )

        return df.dropna(subset=["Timestamp"])

    except (pd.errors.EmptyDataError, OSError, ValueError):
        return pd.DataFrame()


# ==================================================
# 5. AI CAMERA PROCESSOR
# ==================================================

class SafeVisionProcessor(VideoProcessorBase):

    def __init__(self):

        from video_preprocessing import VideoPreprocessor
        from alerts import AlertManager
        from violence_detection import ViolenceDetector

        self.lock = threading.Lock()

        self.preprocessor = VideoPreprocessor(
            sequence_length=16,
            image_size=224
        )

        self.alert_manager = AlertManager(
            log_path=str(DATA_FILE),
            cooldown_seconds=30
        )

        self.detector = None

        self.latest_result = None
        self.error_message = None
        self.model_status = "LOADING MODEL"

        self.last_prediction_time = 0
        self.prediction_interval = 1.0

        self.frame_count = 0

        try:

            import torch

            torch.set_num_threads(2)

            self.detector = ViolenceDetector(
                threshold=0.40
            )

            self.model_status = "AI MODEL READY"

        except Exception as error:

            self.error_message = str(error)
            self.model_status = "MODEL ERROR"

            print("Model loading error:", error)

    def recv(self, video_frame):

        frame = video_frame.to_ndarray(
            format="bgr24"
        )

        self.frame_count += 1

        # Sample every fifth frame
        if self.frame_count % 5 == 0 and self.detector is not None:

            try:

                video_tensor = self.preprocessor.add_frame(frame)

                current_time = time.monotonic()

                if (
                    video_tensor is not None
                    and current_time - self.last_prediction_time
                    >= self.prediction_interval
                ):

                    self.last_prediction_time = current_time

                    result = self.detector.predict(video_tensor)

                    with self.lock:
                        self.latest_result = result

                    self.alert_manager.process_result(result)

                    print("\nAI ANALYSIS")
                    print("Prediction:", result["prediction"])
                    print("Violence:", result["violence_score"], "%")
                    print("Non-Violence:", result["non_violence_score"], "%")

            except Exception as error:

                self.error_message = str(error)
                print("Analysis error:", error)

        with self.lock:
            result = self.latest_result

        if result is None:

            status = "COLLECTING VIDEO FRAMES"
            violence = 0
            non_violence = 0
            color = (0, 215, 255)

        else:

            violence = result["violence_score"]
            non_violence = result["non_violence_score"]

            if result["potential_violence"]:

                status = "POTENTIAL VIOLENCE FLAG"
                color = (68, 68, 239)

            else:

                status = "NO VIOLENCE FLAGGED"
                color = (129, 185, 16)

        # Semi-transparent HUD panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (330, 140), (20, 14, 8), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        # Accent bar showing current state
        cv2.rectangle(frame, (10, 10), (14, 140), color, -1)

        cv2.putText(
            frame,
            "SAFEVISION | LIVE",
            (24, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 211, 34),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            status,
            (24, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            f"Violence: {violence:.2f}%",
            (24, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            f"Non-Violence: {non_violence:.2f}%",
            (24, 112),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            self.model_status,
            (24, 133),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 120),
            1,
            cv2.LINE_AA
        )

        return video_frame.from_ndarray(
            frame,
            format="bgr24"
        )


# ==================================================
# 6. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            <div class="brand-logo">🛡️</div>
            <div>
                <div class="brand-name">SAFEVISION</div>
                <div class="brand-tag">AI Security Monitoring</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown('<div class="side-label">Navigation</div>', unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        [
            "📊  Overview",
            "📷  Camera Analysis",
            "📋  Event History",
            "ℹ️  About System"
        ],
        label_visibility="collapsed"
    )

    page = page.split("  ", 1)[1]

    st.divider()

    st.markdown('<div class="side-label">System Status</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="sys-row">
            <span class="sys-key">Dashboard</span>
            <span class="sys-val"><span class="dot"></span>Local</span>
        </div>
        <div class="sys-row">
            <span class="sys-key">Processing</span>
            <span class="sys-val">CPU</span>
        </div>
        <div class="sys-row">
            <span class="sys-key">Camera</span>
            <span class="sys-val">User controlled</span>
        </div>
        <div class="sys-row">
            <span class="sys-key">Privacy</span>
            <span class="sys-val">Local only</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    if st.button("🔄 Refresh Dashboard", use_container_width=True):
        st.rerun()

    st.caption("SafeVision | Version 2.1")


# ==================================================
# 7. DASHBOARD METRICS
# ==================================================

events = load_events()

total_events = len(events)

if not events.empty:

    average_score = events["Violence Score"].mean()
    highest_score = events["Violence Score"].max()
    latest_event = events["Timestamp"].max()

else:

    average_score = 0
    highest_score = 0
    latest_event = None


# ==================================================
# 8. OVERVIEW
# ==================================================

if page == "Overview":

    page_header(
        'SafeVision <span>AI Dashboard</span>',
        "Intelligent video analysis · Potential incident monitoring · Event analytics"
    )

    section("System Overview")

    columns = st.columns(4, gap="medium")

    with columns[0]:
        metric_card(
            "Total Alerts", str(total_events), "🚨", "#3b82f6",
            note="Flagged events on record"
        )

    with columns[1]:
        metric_card(
            "Average Score", f"{average_score:.1f}%", "📈", "#22d3ee",
            progress=average_score,
            note="Mean violence score"
        )

    with columns[2]:
        metric_card(
            "Highest Score", f"{highest_score:.1f}%", "🔥",
            "#ef4444" if highest_score >= ALERT_THRESHOLD else "#f59e0b",
            progress=highest_score,
            note="Peak violence score"
        )

    with columns[3]:
        metric_card(
            "Latest Event",
            latest_event.strftime("%d %b %Y")
            if latest_event is not None else "No events",
            "🕒", "#10b981",
            note=(
                latest_event.strftime("at %H:%M:%S")
                if latest_event is not None else "Nothing recorded yet"
            )
        )

    section("Monitoring Status")

    st.markdown("""
    <div class="status-box">
        <div class="icon">🟢</div>
        <div>
            <div class="title">Dashboard operational</div>
            <div class="desc">Open Camera Analysis to start webcam monitoring.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    section("Violence Score Analytics")

    if not events.empty:

        chart_data = events[
            ["Timestamp", "Violence Score"]
        ].copy()

        base = alt.Chart(chart_data).encode(
            x=alt.X(
                "Timestamp:T",
                title=None,
                axis=alt.Axis(labelColor="#8fa0c2", gridColor="#1a2640",
                              domainColor="#22314f", tickColor="#22314f")
            ),
            y=alt.Y(
                "Violence Score:Q",
                title="Violence score (%)",
                scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(labelColor="#8fa0c2", titleColor="#8fa0c2",
                              gridColor="#1a2640", domainColor="#22314f")
            )
        )

        area = base.mark_area(
            line={"color": "#3b82f6", "strokeWidth": 2.5},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color="rgba(59,130,246,0.45)", offset=0),
                    alt.GradientStop(color="rgba(59,130,246,0.02)", offset=1)
                ],
                x1=1, x2=1, y1=1, y2=0
            ),
            interpolate="monotone"
        )

        points = base.mark_circle(
            size=55, color="#22d3ee"
        ).encode(
            tooltip=[
                alt.Tooltip("Timestamp:T", title="Time"),
                alt.Tooltip("Violence Score:Q", format=".2f", title="Score %")
            ]
        )

        rule = alt.Chart(
            pd.DataFrame({"y": [ALERT_THRESHOLD]})
        ).mark_rule(
            color="#ef4444", strokeDash=[6, 4], strokeWidth=1.5
        ).encode(y="y:Q")

        chart = (
            (area + points + rule)
            .properties(height=320, background="transparent")
            .configure_view(strokeWidth=0)
        )

        st.altair_chart(chart, use_container_width=True)

        st.caption(
            f"Dashed red line marks the {ALERT_THRESHOLD}% alert threshold."
        )

    else:

        st.info("No event data available yet.")

    section("Recent Events")

    if not events.empty:

        st.dataframe(
            events.sort_values(
                "Timestamp", ascending=False
            ).head(5),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No potential-violence events recorded.")


# ==================================================
# 9. CAMERA ANALYSIS
# ==================================================

elif page == "Camera Analysis":

    page_header(
        '📷 Live <span>Camera Analysis</span>',
        "Real-time webcam analysis using the X3D-M violence classification model",
        pill="● LIVE MONITOR"
    )

    st.markdown(
        '<div class="notice">⚠️ Close <b>live_detection_smooth.py</b> '
        'before starting the dashboard camera.</div>',
        unsafe_allow_html=True
    )

    video_col, info_col = st.columns([3, 2], gap="large")

    with video_col:

        section("Camera Feed")

        ctx = webrtc_streamer(
            key="safevision-camera",
            video_processor_factory=SafeVisionProcessor,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            rtc_configuration={
                "iceServers": [
                    {
                        "urls": ["stun:stun.l.google.com:19302"]
                    }
                ]
            },
            async_processing=True
        )

    with info_col:

        section("AI Analysis")

        @st.fragment(run_every="2s")
        def live_metrics():

            if not ctx.state.playing:

                st.info("Camera is stopped. Press START to begin analysis.")
                return

            processor = ctx.video_processor

            if processor is None:

                st.info("Initializing camera processor...")
                return

            ready = processor.model_status == "AI MODEL READY"

            st.markdown(
                f"""
                <div class="panel" style="margin-bottom:14px">
                    <div class="kv">
                        <span class="k">Model status</span>
                        <span class="v" style="color:{'#34d399' if ready else '#fbbf24'}">
                            {processor.model_status}
                        </span>
                    </div>
                    <div class="kv">
                        <span class="k">Sequence length</span>
                        <span class="v">16 frames</span>
                    </div>
                    <div class="kv">
                        <span class="k">Alert threshold</span>
                        <span class="v">{ALERT_THRESHOLD}%</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if processor.error_message:

                st.error(processor.error_message)
                return

            with processor.lock:
                result = processor.latest_result

            if result is None:

                st.info(
                    "Collecting 16 sampled frames. "
                    "Waiting for the first prediction."
                )

                return

            flagged = result["potential_violence"]

            st.markdown('<div class="panel">', unsafe_allow_html=True)

            score_bar(
                "Violence Score",
                result["violence_score"],
                "#ef4444" if flagged else "#f59e0b"
            )

            score_bar(
                "Non-Violence Score",
                result["non_violence_score"],
                "#10b981"
            )

            st.markdown(
                f"""
                <div class="kv">
                    <span class="k">Prediction</span>
                    <span class="v">{result['prediction']}</span>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown('</div>', unsafe_allow_html=True)

            if flagged:

                st.markdown(
                    '<div class="verdict alert">🚨 Potential violence flagged. '
                    'Human verification required.</div>',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    '<div class="verdict safe">✅ No potential-violence flag '
                    'in the latest prediction.</div>',
                    unsafe_allow_html=True
                )

        live_metrics()

    st.markdown(
        '<div class="disclaimer">ℹ️ AI scores are estimates, not proof of '
        'violence. Human verification is required.</div>',
        unsafe_allow_html=True
    )


# ==================================================
# 10. EVENT HISTORY
# ==================================================

elif page == "Event History":

    page_header(
        '📋 Event <span>History</span>',
        "Complete log of flagged events with scores and timestamps",
        pill=f"● {total_events} RECORDS"
    )

    if not events.empty:

        display_events = events.sort_values(
            "Timestamp", ascending=False
        )

        st.markdown(
            f"""
            <div class="chip-row">
                <div class="chip">Records: {total_events}</div>
                <div class="chip">Peak: {highest_score:.1f}%</div>
                <div class="chip">Average: {average_score:.1f}%</div>
                <div class="chip">Latest: {latest_event.strftime('%d %b %Y, %H:%M')}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.dataframe(
            display_events,
            use_container_width=True,
            hide_index=True
        )

        st.write("")

        st.download_button(
            "⬇️ DOWNLOAD EVENT HISTORY",
            data=display_events.to_csv(index=False),
            file_name="safevision_event_history.csv",
            mime="text/csv"
        )

    else:

        st.info("No events recorded yet.")


# ==================================================
# 11. ABOUT SYSTEM
# ==================================================

elif page == "About System":

    page_header(
        'About <span>SafeVision</span>',
        "Webcam violence detection prototype",
        pill="● VERSION 2.1"
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">SafeVision AI</div>
        <div class="panel-sub" style="font-size:14px; line-height:1.6; margin-top:6px">
            SafeVision is a computer vision prototype that analyzes short webcam
            video sequences and flags potential violence-related activity.
        </div>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")

    with left:

        section("Technology Stack")

        st.markdown("""
        <div class="tech-grid">
            <div class="tech-chip">Python</div>
            <div class="tech-chip">PyTorch</div>
            <div class="tech-chip">X3D-M</div>
            <div class="tech-chip">OpenCV</div>
            <div class="tech-chip">YOLO</div>
            <div class="tech-chip">Streamlit</div>
            <div class="tech-chip">Streamlit-WebRTC</div>
            <div class="tech-chip">Pandas</div>
        </div>
        """, unsafe_allow_html=True)

        section("Privacy")

        st.markdown("""
        <div class="panel">
            <ul class="feature-list">
                <li>User-controlled camera</li>
                <li>Local AI processing</li>
                <li>No video recording by default</li>
                <li>Event metadata saved in local CSV</li>
                <li>No cloud AI inference</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with right:

        section("Important Limitations")

        st.markdown("""
        <div class="notice" style="line-height:1.7">
            Predictions are estimates, not proof of violence.
            Model accuracy and threshold calibration require testing
            against appropriately labelled video data.
            <br><br>
            <b>Human verification is required for every flagged event.</b>
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# 12. FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    SafeVision · AI Video Monitoring · Local Processing · 2026
</div>
""", unsafe_allow_html=True)
