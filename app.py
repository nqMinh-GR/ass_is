"""
app.py — Football Detection Streamlit App
Gọi pipeline.py thật sự; models được inject vào st.session_state
từ notebook trước khi khởi động app.
"""

import os
import sys
import time
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from collections import deque

# ── Đảm bảo import được db.py và pipeline.py từ cùng thư mục ────────────────
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from db import (
    init_db, authenticate,
    get_all_users, create_user, update_user,
    get_upload_logs, get_user_max_mb, log_upload,
    get_hyperparams, set_hyperparam,
    log_training_upload, get_training_uploads,
)
from pipeline import (
    BallPossessionTracker,
    process_frame,
    process_video,
    train_team_classifier,
)

# ══════════════════════════════════════════════════════════════════════════════
# Page config & CSS
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="⚽ Football Detection Platform",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');
:root {
    --green:#00e676; --pink:#ff1744; --blue:#00b0ff;
    --gold:#ffd600;  --bg:#0d0f14;  --surface:#161a22;
    --border:#252933; --text:#e8eaf0; --muted:#5a6170;
}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background:var(--bg)!important;color:var(--text)!important;}
#MainMenu,footer,header{visibility:hidden;}
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border);}
[data-testid="stSidebar"] *{color:var(--text)!important;}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:22px 26px;margin-bottom:18px;}
.metric-row{display:flex;gap:16px;flex-wrap:wrap;margin-bottom:20px;}
.metric-tile{flex:1 1 160px;background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:18px 22px;text-align:center;}
.metric-tile .val{font-family:'Space Mono',monospace;font-size:2rem;font-weight:700;line-height:1;color:var(--green);}
.metric-tile .lbl{font-size:.75rem;color:var(--muted);margin-top:6px;text-transform:uppercase;letter-spacing:.08em;}
.section-title{font-family:'Space Mono',monospace;font-size:.7rem;letter-spacing:.15em;text-transform:uppercase;color:var(--muted);border-bottom:1px solid var(--border);padding-bottom:8px;margin:28px 0 16px;}
.badge{display:inline-block;font-size:.68rem;font-family:'Space Mono',monospace;padding:2px 9px;border-radius:4px;text-transform:uppercase;letter-spacing:.06em;}
.badge-admin{background:#1a1200;color:var(--gold);border:1px solid var(--gold);}
.badge-ds{background:#001a22;color:var(--blue);border:1px solid var(--blue);}
.badge-user{background:#001a0d;color:var(--green);border:1px solid var(--green);}
.stButton>button{background:var(--surface)!important;color:var(--text)!important;border:1px solid var(--border)!important;border-radius:6px!important;transition:all .15s;}
.stButton>button:hover{border-color:var(--green)!important;color:var(--green)!important;}
[data-testid="stFileUploader"]{border:1px dashed var(--border)!important;border-radius:8px!important;background:var(--surface)!important;}
.param-group{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:18px 20px;margin-bottom:14px;}
.param-group-title{font-family:'Space Mono',monospace;font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;color:var(--blue);margin-bottom:14px;}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Init
# ══════════════════════════════════════════════════════════════════════════════
init_db()

UPLOAD_DIR   = os.environ.get("FOOTBALL_UPLOAD_DIR",   "/content/football_uploads")
TRAINING_DIR = os.environ.get("FOOTBALL_TRAINING_DIR", "/content/football_training_data")
OUTPUT_DIR   = os.environ.get("FOOTBALL_OUTPUT_DIR",   "/content/football_outputs")
for d in (UPLOAD_DIR, TRAINING_DIR, OUTPUT_DIR):
    os.makedirs(d, exist_ok=True)

for key in ("user", "page", "team_classifier", "H_buffer", "possession_tracker"):
    if key not in st.session_state:
        st.session_state[key] = None

if st.session_state.page is None:
    st.session_state.page = "dashboard"


# ══════════════════════════════════════════════════════════════════════════════
# Model accessor — load từ pickle cache được notebook ghi ra trước khi chạy app
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading models…")
def _load_models():
    """
    Load models từ pickle cache một lần duy nhất (cached).
    File cache được notebook ghi ra qua biến môi trường FOOTBALL_MODEL_CACHE.
    """
    import pickle
    cache_path = os.environ.get("FOOTBALL_MODEL_CACHE", "/content/football_models.pkl")
    if not os.path.exists(cache_path):
        return None, None
    try:
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        return data.get("PLAYER_DETECTION_MODEL"), data.get("FIELD_DETECTION_MODEL")
    except Exception as e:
        st.error(f"Failed to load model cache: {e}")
        return None, None


def get_models():
    """Trả về (player_model, field_model) từ cache."""
    return _load_models()


def models_ready() -> bool:
    pm, fm = get_models()
    return pm is not None and fm is not None


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def role_badge(role: str) -> str:
    cls = {"admin": "badge-admin", "datascientist": "badge-ds"}.get(role, "badge-user")
    return f'<span class="badge {cls}">{role}</span>'


def _save_upload(video_bytes: bytes, filename: str) -> str:
    """Lưu bytes video ra UPLOAD_DIR, trả về đường dẫn."""
    path = os.path.join(UPLOAD_DIR, filename)
    with open(path, "wb") as f:
        f.write(video_bytes)
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Login
# ══════════════════════════════════════════════════════════════════════════════

def page_login():
    _, col, _ = st.columns([1, 1.4, 1])
    with col:
        st.markdown("<div style='height:80px'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div style='text-align:center;margin-bottom:36px;'>
            <div style='font-size:3.5rem'>⚽</div>
            <div style='font-family:"Space Mono",monospace;font-size:1.3rem;font-weight:700;margin-top:10px;'>
                FOOTBALL DETECTION</div>
            <div style='font-size:.72rem;color:#5a6170;letter-spacing:.18em;text-transform:uppercase;margin-top:6px;'>
                YOLOv8 Analytics Platform</div>
        </div>""", unsafe_allow_html=True)
        with st.form("login_form"):
            username  = st.text_input("Username", placeholder="Enter username")
            password  = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Sign In", use_container_width=True)
        if submitted:
            if not username or not password:
                st.error("Please fill in both fields.")
            else:
                user = authenticate(username, password)
                if user:
                    st.session_state.user = dict(user)
                    st.session_state.page = "dashboard"
                    st.rerun()
                else:
                    st.error("Invalid credentials or account disabled.")
        st.markdown("""
        <div style='margin-top:28px;padding:14px 18px;background:#161a22;
                    border:1px solid #252933;border-radius:8px;font-size:.78rem;color:#5a6170;'>
            <b style='color:#e8eaf0'>Default accounts:</b><br>
            admin / admin123 &nbsp;·&nbsp; datascientist / ds123 &nbsp;·&nbsp; user1 / user123
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar():
    user = st.session_state.user
    role = user["role"]
    with st.sidebar:
        st.markdown("""
        <div style='padding:18px 0 28px;border-bottom:1px solid #252933;margin-bottom:24px;
                    display:flex;align-items:center;gap:10px;'>
            <div style='font-size:2rem'>⚽</div>
            <div>
                <div style='font-family:"Space Mono",monospace;font-size:.9rem;font-weight:700;'>FOOTBALL DETECT</div>
                <div style='font-size:.65rem;color:#5a6170;letter-spacing:.1em;text-transform:uppercase;margin-top:3px;'>
                    YOLOv8 Platform</div>
            </div>
        </div>""", unsafe_allow_html=True)

        # Model status indicator
        ok = models_ready()
        dot = "🟢" if ok else "🔴"
        st.markdown(
            f"<div style='font-size:.78rem;color:#5a6170;margin-bottom:6px;'>"
            f"{dot} Models {'ready' if ok else 'not loaded'}</div>",
            unsafe_allow_html=True,
        )

        st.markdown(f"""
        <div style='padding:12px 14px;background:#0a1208;border:1px solid #1a2e1a;
                    border-radius:8px;margin-bottom:22px;'>
            <div style='font-size:.78rem;color:#5a6170;margin-bottom:4px;'>Signed in as</div>
            <div style='font-weight:600;font-size:.95rem;'>{user["username"]}</div>
            <div style='margin-top:6px;'>{role_badge(role)}</div>
        </div>""", unsafe_allow_html=True)

        nav = [("dashboard", "📊", "Dashboard")]
        if role == "user":
            nav += [("upload_video","📤","Upload & Process"),("my_uploads","🎬","My Uploads")]
        elif role == "admin":
            nav += [("user_management","👥","User Management"),
                    ("upload_stats","📈","Upload Stats"),("all_logs","📋","All Logs")]
        elif role == "datascientist":
            nav += [("hyperparams","⚙️","Hyperparameters"),
                    ("training_data","📂","Training Data"),("training_history","🗃️","Data History")]

        for key, icon, label in nav:
            if st.button(f"{icon}  {label}", key=f"nav_{key}", use_container_width=True):
                st.session_state.page = key
                st.rerun()

        st.markdown("<div style='height:1px;background:#252933;margin:18px 0;'></div>",
                    unsafe_allow_html=True)
        if st.button("🚪  Sign Out", use_container_width=True):
            st.session_state.user = None
            st.session_state.page = "dashboard"
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# Dashboard
# ══════════════════════════════════════════════════════════════════════════════

def page_dashboard():
    user = st.session_state.user
    role = user["role"]
    st.markdown("## 📊 Dashboard")
    st.markdown(f"<p style='color:#5a6170'>Welcome back, <b>{user['username']}</b></p>",
                unsafe_allow_html=True)

    users_data = get_all_users()
    params     = get_hyperparams()

    if role == "admin":
        st.markdown("""<div class="metric-row">
            <div class="metric-tile"><div class="val">{}</div><div class="lbl">Total Users</div></div>
            <div class="metric-tile"><div class="val">{}</div><div class="lbl">Total Logins</div></div>
            <div class="metric-tile"><div class="val">{}</div><div class="lbl">Total Uploads</div></div>
            <div class="metric-tile"><div class="val">{}</div><div class="lbl">Active Users</div></div>
        </div>""".format(
            len(users_data),
            sum(u["login_count"] for u in users_data),
            sum(u["upload_count"] for u in users_data),
            sum(1 for u in users_data if u["is_active"]),
        ), unsafe_allow_html=True)

    elif role == "datascientist":
        training_uploads = get_training_uploads()
        st.markdown("""<div class="metric-row">
            <div class="metric-tile"><div class="val">{}</div><div class="lbl">Hyperparameters</div></div>
            <div class="metric-tile"><div class="val">{}</div><div class="lbl">Training Uploads</div></div>
            <div class="metric-tile"><div class="val">{}</div><div class="lbl">Conf Threshold</div></div>
            <div class="metric-tile"><div class="val">{}</div><div class="lbl">Possession Thresh</div></div>
        </div>""".format(
            len(params), len(training_uploads),
            params.get("CONF_THRESHOLD", "—"), params.get("POSSESSION_THRESHOLD", "—"),
        ), unsafe_allow_html=True)

    else:  # user
        my_uploads = get_upload_logs(user["id"])
        max_mb     = get_user_max_mb(user["id"])
        used_mb    = sum(u["size_mb"] for u in my_uploads)
        st.markdown("""<div class="metric-row">
            <div class="metric-tile"><div class="val">{}</div><div class="lbl">My Uploads</div></div>
            <div class="metric-tile"><div class="val">{:.0f} MB</div><div class="lbl">Storage Used</div></div>
            <div class="metric-tile"><div class="val">{:.0f} MB</div><div class="lbl">Storage Limit</div></div>
        </div>""".format(len(my_uploads), used_mb, max_mb), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Active Pipeline Configuration</div>',
                unsafe_allow_html=True)
    cols = st.columns(4)
    for i, (k, label) in enumerate([
        ("CONF_THRESHOLD","Detection Conf"), ("RANSAC_THRESHOLD","RANSAC Thresh"),
        ("POSSESSION_THRESHOLD","Possession Thresh"), ("HOMOGRAPHY_HISTORY","Homo. History"),
    ]):
        cols[i].metric(label, params.get(k, "—"))


# ══════════════════════════════════════════════════════════════════════════════
# User — Upload & Process  (FULL PIPELINE)
# ══════════════════════════════════════════════════════════════════════════════

def page_upload_video():
    user   = st.session_state.user
    max_mb = get_user_max_mb(user["id"])

    st.markdown("## 📤 Upload & Process Video")

    # ── Model check ──────────────────────────────────────────────────────────
    if not models_ready():
        st.error(
            "⚠️ Models chưa được load. "
            "Hãy chạy cell **'Inject models into Streamlit'** trong notebook trước."
        )
        return

    player_model, field_model = get_models()

    st.markdown(
        f"<p style='color:#5a6170'>Max allowed size: <b>{max_mb:.0f} MB</b> per video</p>",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Drop your match video here",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if not uploaded:
        return

    size_mb = uploaded.size / (1024 ** 2)
    st.info(f"🎬 **{uploaded.name}** — {size_mb:.2f} MB")

    if size_mb > max_mb:
        st.error(f"❌ File exceeds your {max_mb:.0f} MB limit.")
        return

    params      = get_hyperparams()
    team_names  = {0: "Team A", 1: "Team B"}
    colors_hex  = {0: "#00BFFF", 1: "#FF1493"}

    col_process, col_preview = st.columns([1, 1])

    with col_process:
        st.markdown('<div class="section-title">Processing Options</div>',
                    unsafe_allow_html=True)
        mode = st.radio(
            "Mode",
            ["🎞️ Full video (process & download)", "🖼️ Single frame preview"],
            help="Full video: xử lý toàn bộ và tải về. Single frame: nhanh hơn, xem thử pipeline.",
        )
        team_a = st.text_input("Team A name", value="Team A")
        team_b = st.text_input("Team B name", value="Team B")
        team_names = {0: team_a, 1: team_b}

    with col_preview:
        st.markdown('<div class="section-title">Current Hyperparams</div>',
                    unsafe_allow_html=True)
        for k in ("CONF_DETECT", "CONF_THRESHOLD", "POSSESSION_THRESHOLD", "HOMOGRAPHY_HISTORY"):
            st.metric(k, params.get(k, "—"))

    if st.button("🚀  Start", use_container_width=True):
        video_bytes = uploaded.getvalue()
        save_path   = _save_upload(
            video_bytes, f"{user['id']}_{int(time.time())}_{uploaded.name}"
        )
        log_upload(user["id"], uploaded.name, size_mb)

        # ── Train team classifier ─────────────────────────────────────────
        with st.spinner("🎽 Training team colour classifier…"):
            team_classifier = train_team_classifier(save_path, player_model, params)
        st.success("✅ Classifier ready.")

        # ════════════════════════════════════════════
        # MODE A: Full video
        # ════════════════════════════════════════════
        if "Full video" in mode:
            output_path = os.path.join(
                OUTPUT_DIR, f"output_{user['id']}_{int(time.time())}.mp4"
            )
            prog_bar  = st.progress(0, text="Processing frames…")
            prog_text = st.empty()

            def _cb(idx, total):
                pct = idx / total
                prog_bar.progress(pct, text=f"Frame {idx}/{total}")
                prog_text.markdown(f"`{pct*100:.1f}%`")

            summary = process_video(
                source_path=save_path,
                target_path=output_path,
                player_model=player_model,
                field_model=field_model,
                team_classifier=team_classifier,
                params=params,
                team_colors_hex=colors_hex,
                team_names=team_names,
                progress_callback=_cb,
            )
            prog_bar.empty(); prog_text.empty()

            st.success(f"✅ Video processed → `{output_path}`")

            # Possession summary
            st.markdown('<div class="section-title">⚽ Ball Possession Summary</div>',
                        unsafe_allow_html=True)
            c0, c1 = st.columns(2)
            c0.metric(f"🔵 {team_names[0]}",
                      f"{summary[0]['seconds']:.1f}s",
                      f"{summary[0]['percent']:.1f}%")
            c1.metric(f"🔴 {team_names[1]}",
                      f"{summary[1]['seconds']:.1f}s",
                      f"{summary[1]['percent']:.1f}%")

            # Download button
            with open(output_path, "rb") as f:
                st.download_button(
                    "⬇️  Download processed video",
                    data=f,
                    file_name=os.path.basename(output_path),
                    mime="video/mp4",
                    use_container_width=True,
                )

        # ════════════════════════════════════════════
        # MODE B: Single frame preview
        # ════════════════════════════════════════════
        else:
            import supervision as sv

            with st.spinner("🔍 Processing first frame…"):
                frame_gen = sv.get_video_frames_generator(save_path)
                frame     = next(frame_gen)

                possession_tracker = BallPossessionTracker(
                    proximity_threshold=float(params.get("POSSESSION_THRESHOLD", 250.0)),
                    fps=25.0,
                )
                H_buffer = deque(maxlen=int(params.get("HOMOGRAPHY_HISTORY", 5)))

                tracker_sv = sv.ByteTrack()
                annotated, radar = process_frame(
                    frame, player_model, field_model,
                    team_classifier, tracker_sv,
                    possession_tracker, H_buffer,
                    params,
                    team_colors_hex=colors_hex,
                    team_names=team_names,
                )

            st.markdown('<div class="section-title">Annotated Frame</div>',
                        unsafe_allow_html=True)
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, use_container_width=True)

            if radar is not None:
                st.markdown('<div class="section-title">Mini-map Radar</div>',
                            unsafe_allow_html=True)
                st.image(cv2.cvtColor(radar, cv2.COLOR_BGR2RGB), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# User — My Uploads
# ══════════════════════════════════════════════════════════════════════════════

def page_my_uploads():
    import pandas as pd
    user = st.session_state.user
    st.markdown("## 🎬 My Uploads")
    logs = get_upload_logs(user["id"])
    if not logs:
        st.info("No uploads yet. Head to **Upload & Process** to get started.")
        return
    df = pd.DataFrame(logs)[["filename", "size_mb", "uploaded_at"]]
    df.columns = ["Filename", "Size (MB)", "Uploaded At"]
    df["Size (MB)"] = df["Size (MB)"].round(2)
    st.dataframe(df, use_container_width=True, hide_index=True)
    total_mb = sum(l["size_mb"] for l in logs)
    max_mb   = get_user_max_mb(user["id"])
    st.caption(f"Total stored: {total_mb:.2f} MB / {max_mb:.0f} MB limit")


# ══════════════════════════════════════════════════════════════════════════════
# Admin pages
# ══════════════════════════════════════════════════════════════════════════════

def page_user_management():
    import pandas as pd
    st.markdown("## 👥 User Management")
    users = get_all_users()
    df = pd.DataFrame(users)[["id","username","role","is_active","max_mb","login_count","upload_count","created_at"]]
    df.columns = ["ID","Username","Role","Active","Max MB","Logins","Uploads","Created"]
    df["Active"] = df["Active"].map({1: "✅ Yes", 0: "❌ No"})
    st.dataframe(df, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        with st.form("edit_user_form"):
            st.markdown("**Modify existing user**")
            target_id  = st.selectbox("User ID", [u["id"] for u in users])
            new_max_mb = st.number_input("Storage limit (MB)", 10.0, 10000.0, 500.0, 50.0)
            new_active = st.selectbox("Status", ["Active", "Disabled"])
            if st.form_submit_button("Save Changes"):
                update_user(target_id, is_active=1 if new_active=="Active" else 0, max_mb=new_max_mb)
                st.success("Updated."); st.rerun()
    with col2:
        with st.form("create_user_form"):
            st.markdown("**Create new account**")
            new_name  = st.text_input("Username")
            new_pwd   = st.text_input("Password", type="password")
            new_role  = st.selectbox("Role", ["user","datascientist","admin"])
            new_limit = st.number_input("Storage limit (MB)", 10.0, value=500.0, step=50.0)
            if st.form_submit_button("Create Account"):
                ok, msg = create_user(new_name, new_pwd, new_role, new_limit)
                (st.success if ok else st.error)(msg)
                if ok: st.rerun()


def page_upload_stats():
    import pandas as pd
    st.markdown("## 📈 Upload Statistics")
    users = get_all_users()
    df_chart = pd.DataFrame({
        "User":    [u["username"]     for u in users],
        "Uploads": [u["upload_count"] for u in users],
    })
    st.bar_chart(df_chart.set_index("User"))
    df = pd.DataFrame(users)[["username","role","login_count","upload_count","max_mb"]]
    df.columns = ["Username","Role","Total Logins","Total Uploads","Max MB"]
    st.dataframe(df, use_container_width=True, hide_index=True)


def page_all_logs():
    import pandas as pd
    st.markdown("## 📋 All Upload Logs")
    logs = get_upload_logs()
    if not logs:
        st.info("No uploads recorded yet."); return
    df = pd.DataFrame(logs)[["username","filename","size_mb","uploaded_at"]]
    df.columns = ["User","Filename","Size (MB)","Uploaded At"]
    df["Size (MB)"] = df["Size (MB)"].round(2)
    st.dataframe(df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# Data Scientist pages
# ══════════════════════════════════════════════════════════════════════════════

def page_hyperparams():
    import json
    st.markdown("## ⚙️ Hyperparameters")
    st.markdown("<p style='color:#5a6170'>Tune pipeline parameters. Changes take effect on next video run.</p>",
                unsafe_allow_html=True)
    params = get_hyperparams()

    with st.form("hyperparam_form"):
        st.markdown('<div class="param-group"><div class="param-group-title">🔍 Detection & Tracking</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        conf_detect  = c1.slider("Detection Confidence (CONF_DETECT)",      0.1, 0.95, float(params.get("CONF_DETECT",   0.3)),  0.05)
        nms_thresh   = c2.slider("NMS Threshold (NMS_THRESHOLD)",            0.1, 0.95, float(params.get("NMS_THRESHOLD", 0.5)),  0.05)
        ball_pad     = c1.number_input("Ball Box Padding px (BALL_PAD_PX)",  1,   50,   int(params.get("BALL_PAD_PX",    10)))
        stride       = c2.number_input("Classifier Stride (STRIDE)",         5,   120,  int(params.get("STRIDE",         30)))
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="param-group"><div class="param-group-title">📐 Homography & Field Projection</div>',
                    unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        conf_thresh   = c3.slider("Keypoint Confidence (CONF_THRESHOLD)",         0.1, 0.95, float(params.get("CONF_THRESHOLD",   0.5)), 0.05)
        ransac_thresh = c4.slider("RANSAC Reprojection Error (RANSAC_THRESHOLD)",  1.0, 30.0, float(params.get("RANSAC_THRESHOLD", 5.0)), 0.5)
        homo_history  = c3.number_input("Smoothing Window (HOMOGRAPHY_HISTORY)",   1,   30,   int(params.get("HOMOGRAPHY_HISTORY", 5)))
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="param-group"><div class="param-group-title">⚽ Ball Possession</div>',
                    unsafe_allow_html=True)
        poss_thresh = st.slider("Possession Proximity (POSSESSION_THRESHOLD)", 50.0, 600.0,
                                float(params.get("POSSESSION_THRESHOLD", 250.0)), 10.0)
        st.markdown("</div>", unsafe_allow_html=True)

        saved = st.form_submit_button("💾  Save All Parameters", use_container_width=True)

    if saved:
        for k, v in [
            ("CONF_DETECT", conf_detect), ("NMS_THRESHOLD", nms_thresh),
            ("BALL_PAD_PX", ball_pad),    ("STRIDE", stride),
            ("CONF_THRESHOLD", conf_thresh), ("RANSAC_THRESHOLD", ransac_thresh),
            ("HOMOGRAPHY_HISTORY", homo_history), ("POSSESSION_THRESHOLD", poss_thresh),
        ]:
            set_hyperparam(k, v)
        st.success("✅ Parameters saved.")

    with st.expander("📄 Current config (JSON)"):
        st.code(json.dumps(get_hyperparams(), indent=2), language="json")
    with st.expander("📋 Copy as Python snippet"):
        st.code("\n".join(f"{k} = {v}" for k, v in get_hyperparams().items()), language="python")


def page_training_data():
    """UI-only: upload training data files (no actual training triggered here)."""
    user = st.session_state.user
    st.markdown("## 📂 Upload Training Data")
    st.markdown("""
    <p style='color:#5a6170'>
        Upload annotated datasets để tiếp tục fine-tune model.<br>
        Accepted: <b>.zip</b> (images + YOLO labels), <b>.yaml</b>, individual <b>.jpg/.png</b>.
    </p>""", unsafe_allow_html=True)

    with st.form("training_upload_form"):
        uploaded_files = st.file_uploader(
            "Upload dataset files",
            type=["zip","yaml","jpg","jpeg","png","txt"],
            accept_multiple_files=True,
        )
        note         = st.text_area("Notes (optional)", height=80)
        col_a, col_b = st.columns(2)
        dataset_type = col_a.selectbox("Dataset type", ["Player Detection","Field Keypoints","Both"])
        split        = col_b.selectbox("Intended split", ["train","valid","test"])
        submitted    = st.form_submit_button("📤  Upload Dataset", use_container_width=True)

    if submitted and uploaded_files:
        prog = st.progress(0, text="Saving files…")
        for i, f in enumerate(uploaded_files, 1):
            size_mb = f.size / (1024 ** 2)
            dest = os.path.join(TRAINING_DIR, f"{user['id']}_{int(time.time())}_{f.name}")
            with open(dest, "wb") as fp:
                fp.write(f.getvalue())
            log_training_upload(user["id"], f.name, size_mb, f"[{dataset_type}|{split}] {note}".strip())
            prog.progress(i / len(uploaded_files), text=f"Saved {f.name}")
        prog.empty()
        st.success(f"✅ {len(uploaded_files)} file(s) uploaded.")

        # Re-train command hint
        params = get_hyperparams()
        with st.expander("🚀 Re-train command (copy to notebook)"):
            st.code(f"""
!yolo task=detect mode=train \\
      model=/content/runs/detect/train/weights/best.pt \\
      data=/content/football_training_data/your_dataset/data.yaml \\
      batch=6 epochs=30 imgsz=1280 \\
      conf={params.get('CONF_DETECT', 0.3)} \\
      iou={params.get('NMS_THRESHOLD', 0.5)} \\
      plots=True
""", language="bash")
    elif submitted:
        st.warning("Select at least one file.")

    # Format guide
    st.markdown('<div class="section-title">Expected Dataset Structure (YOLO)</div>',
                unsafe_allow_html=True)
    st.code("""
dataset.zip
├── images/
│   ├── train/
│   └── valid/
├── labels/
│   ├── train/
│   └── valid/
└── data.yaml
""", language="text")


def page_training_history():
    import pandas as pd
    st.markdown("## 🗃️ Training Data History")
    uploads = get_training_uploads()
    if not uploads:
        st.info("No training data uploaded yet."); return
    df = pd.DataFrame(uploads)[["username","filename","size_mb","note","uploaded_at"]]
    df.columns = ["Uploader","Filename","Size (MB)","Notes","Uploaded At"]
    df["Size (MB)"] = df["Size (MB)"].round(3)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption(f"Total: {sum(u['size_mb'] for u in uploads):.2f} MB across {len(uploads)} file(s)")


# ══════════════════════════════════════════════════════════════════════════════
# Router
# ══════════════════════════════════════════════════════════════════════════════

def main():
    if st.session_state.user is None:
        page_login()
        return

    render_sidebar()
    role = st.session_state.user["role"]
    page = st.session_state.page

    dispatch = {
        "dashboard":        (page_dashboard, None),
        "upload_video":     (page_upload_video,     "user"),
        "my_uploads":       (page_my_uploads,       "user"),
        "user_management":  (page_user_management,  "admin"),
        "upload_stats":     (page_upload_stats,      "admin"),
        "all_logs":         (page_all_logs,          "admin"),
        "hyperparams":      (page_hyperparams,       "datascientist"),
        "training_data":    (page_training_data,     "datascientist"),
        "training_history": (page_training_history,  "datascientist"),
    }

    entry = dispatch.get(page)
    if entry is None:
        st.warning("Page not found.")
        return

    fn, required_role = entry
    if required_role is None or role == required_role:
        fn()
    else:
        st.warning("Access denied.")


if __name__ == "__main__":
    main()
