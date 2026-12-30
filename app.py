import base64
import html
import os
import time
from pathlib import Path
import pandas as pd
import streamlit as st

# Sinkronkan Streamlit Cloud secrets ke environment sebelum modul rag dimuat.
if st.runtime.exists():
    try:
        for _k, _v in st.secrets.items():
            if isinstance(_v, (str, int, float, bool)):
                os.environ.setdefault(_k, str(_v))
    except Exception:
        pass

import rag
from rag import (LLM_MODEL, PROMPT_TECHNIQUES, TOP_K, VISION_MODEL,
                 ask_with_memory, dataset_summary, evaluate_criteria,
                 generate, is_dataset_query, relevansi_konteks, search)

MODEL_OPTIONS = [
    "gemini-4-hydrogen",
    "qwen3-8-flash",
    "solar-mini-4-5:free",
    "glm-5-3-flash",
]

VISION_OPTIONS = [
    "gemini-4-hydrogen",
    "glm-4-6v-flash:free",
]

st.set_page_config(
    page_title="SkinCare Lab — Multimodal RAG",
    page_icon="SC",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# SESSION STATE DEFAULTS
# ---------------------------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "Chat"
if "msg" not in st.session_state:
    st.session_state.msg = []
if "lc_history" not in st.session_state:
    st.session_state.lc_history = []
if "cmp_history" not in st.session_state:
    st.session_state.cmp_history = []
if "model_chat" not in st.session_state:
    st.session_state.model_chat = LLM_MODEL if LLM_MODEL in MODEL_OPTIONS else MODEL_OPTIONS[0]
if "model_vision" not in st.session_state:
    st.session_state.model_vision = VISION_MODEL if VISION_MODEL in VISION_OPTIONS else VISION_OPTIONS[0]
if "pakai_memori" not in st.session_state:
    st.session_state.pakai_memori = True
if "ekstraktif" not in st.session_state:
    st.session_state.ekstraktif = False
if "prompt_technique" not in st.session_state:
    st.session_state.prompt_technique = "Zero-Shot"
if "structured_output" not in st.session_state:
    st.session_state.structured_output = False
if "use_judge" not in st.session_state:
    st.session_state.use_judge = False
if "model_banding" not in st.session_state:
    st.session_state.model_banding = MODEL_OPTIONS[:3]
else:
    st.session_state.model_banding = [
        m for m in st.session_state.model_banding if m in MODEL_OPTIONS
    ] or MODEL_OPTIONS[:3]


# ---------------------------------------------------------------------------
# MODERN SAAS MEDICAL UI CSS (LIGHT THEME LOCKED + HIGH CONTRAST)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

:root {
    --blue: #2563EB;
    --blue-dark: #1D4ED8;
    --bg: #F8FAFC;
    --surface: #FFFFFF;
    --ink: #0F172A;
    --muted: #64748B;
    --border: #E2E8F0;
    color-scheme: light !important;
}

/* Sembunyikan chrome bawaan Streamlit */
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
#MainMenu,
footer {
    display: none !important;
}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.block-container {
    max-width: 1020px !important;
    padding-top: 1.1rem !important;
    padding-bottom: 6.5rem !important;
}

/* Pastikan teks markdown & widget selalu kontras */
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span:not(.sc-brand-title):not(.sc-section-title):not(.sc-pill):not(.sc-tag),
label,
[data-testid="stWidgetLabel"] p {
    color: #0F172A !important;
}

/* Topbar buttons & popover */
div.stButton > button,
div[data-testid="stPopover"] > button {
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    transition: all 0.15s ease !important;
}

div.stButton > button[kind="secondary"] {
    border: 1px solid #E2E8F0 !important;
    background-color: #FFFFFF !important;
    color: #334155 !important;
    padding: 0.55rem 0.85rem !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
    height: auto !important;
    white-space: normal !important;
}

div.stButton > button[kind="secondary"] p {
    color: #334155 !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    line-height: 1.4 !important;
}

div.stButton > button[kind="secondary"]:hover {
    background-color: #EFF6FF !important;
    color: #2563EB !important;
}

div.stButton > button[kind="secondary"]:hover p {
    color: #2563EB !important;
}

div[data-testid="stPopover"] > button {
    border: 1px solid #E2E8F0 !important;
    background-color: #FFFFFF !important;
    color: #334155 !important;
    padding: 0.42rem 0.8rem !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
}

div[data-testid="stPopover"] > button p,
div[data-testid="stPopover"] > button svg {
    color: #334155 !important;
    fill: #334155 !important;
}

div[data-testid="stPopover"] > button:hover {
    border-color: #CBD5E1 !important;
    background-color: #F8FAFC !important;
}

div.stButton > button[kind="primary"] {
    border: 1px solid #2563EB !important;
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    padding: 0.42rem 0.9rem !important;
    box-shadow: 0 1px 3px rgba(37, 99, 235, 0.25) !important;
}

div.stButton > button[kind="primary"] p,
div.stButton > button[kind="primary"] span {
    color: #FFFFFF !important;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #1D4ED8 !important;
}

/* Quick-action suggestion card buttons */
.sc-quick-wrap div.stButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    padding: 0.9rem 1rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 82px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
}

.sc-quick-wrap div.stButton > button[kind="secondary"]:hover {
    border-color: #93C5FD !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.08) !important;
}

.sc-quick-wrap div.stButton > button[kind="secondary"] p {
    color: #0F172A !important;
    font-size: 0.84rem !important;
    line-height: 1.45 !important;
    text-align: left !important;
}

/* Popover panel & dropdown kontras terang */
[data-testid="stPopoverBody"],
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="select"] > div,
ul[role="listbox"],
ul[role="listbox"] li {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border-radius: 10px !important;
}

/* Chat input: floating white pill */
[data-testid="stChatInput"] {
    border-radius: 16px !important;
    border: 1px solid #E2E8F0 !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.07) !important;
    padding: 0.25rem 0.4rem !important;
}

[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
    background-color: #FFFFFF !important;
    border-radius: 14px !important;
    color: #0F172A !important;
}

[data-testid="stChatInput"] textarea {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    caret-color: #2563EB !important;
    font-family: 'Inter', sans-serif !important;
    -webkit-text-fill-color: #0F172A !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #94A3B8 !important;
    -webkit-text-fill-color: #94A3B8 !important;
    opacity: 1 !important;
}

[data-testid="stChatInputSubmitButton"] {
    background-color: #2563EB !important;
    border-radius: 9999px !important;
    color: #FFFFFF !important;
}

[data-testid="stChatInputSubmitButton"] svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

[data-testid="stChatInput"] button:not([data-testid="stChatInputSubmitButton"]) svg {
    color: #64748B !important;
    fill: #64748B !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    border-radius: 14px !important;
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    padding: 1rem 1.25rem !important;
    margin-bottom: 0.75rem !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background-color: #EFF6FF !important;
    border-color: #DBEAFE !important;
}

[data-testid="stExpander"],
[data-testid="stDataFrame"] {
    border-radius: 12px !important;
    border-color: #E2E8F0 !important;
    background-color: #FFFFFF !important;
}

/* Brand & section bar */
.sc-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 0;
}
.sc-brand-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-weight: 700;
    font-size: 1.08rem;
    color: #0F172A !important;
    letter-spacing: -0.02em;
}
.sc-nav-rule {
    border-bottom: 1px solid #E2E8F0;
    margin: 0.45rem 0 1.25rem 0;
}
.sc-section-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 1rem;
}
.sc-section-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-weight: 700;
    font-size: 1.02rem;
    color: #0F172A !important;
}
.sc-pills-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}
.sc-pill {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    padding: 4px 10px;
    border-radius: 9999px;
}
.sc-pill-model {
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #2563EB !important;
}
.sc-pill-mem-on {
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    color: #059669 !important;
}
.sc-pill-mem-off {
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    color: #64748B !important;
}
.sc-welcome-card {
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    background: #FFFFFF;
    padding: 1.35rem 1.5rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.sc-welcome-text {
    font-size: 0.95rem;
    color: #334155 !important;
    margin: 0.65rem 0 0.85rem 0;
}
.sc-tag {
    display: inline-block;
    font-family: 'Inter', sans-serif;
    font-size: 0.75rem;
    font-weight: 500;
    padding: 4px 11px;
    border-radius: 9999px;
    margin-right: 6px;
    margin-top: 4px;
}
.sc-tag-indigo { background: #EEF2FF; color: #4F46E5 !important; }
.sc-tag-cyan   { background: #ECFEFF; color: #0891B2 !important; }
.sc-tag-purple { background: #FAF5FF; color: #9333EA !important; }
.sc-tag-blue   { background: #EFF6FF; color: #2563EB !important; }

.sc-cmp-card {
    border: 1px solid #BFDBFE;
    border-top: 3px solid #2563EB;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    background: #FFFFFF;
    margin-bottom: 0.5rem;
}
.sc-cmp-card.norag {
    border-color: #E2E8F0;
    border-top-color: #94A3B8;
    background: #F8FAFC;
}
.sc-cmp-head {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.76rem;
    font-weight: 600;
    color: #2563EB !important;
    text-transform: uppercase;
}
.sc-cmp-card.norag .sc-cmp-head {
    color: #475569 !important;
}

/* Dataset Visual Cards (matching gallery mockup) */
.sc-stat-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.9rem 1.15rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.9rem;
}
.sc-stat-val {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #2563EB !important;
    line-height: 1.2;
}
.sc-stat-lbl {
    font-size: 0.78rem;
    color: #64748B !important;
    margin-top: 2px;
}
.sc-ds-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 18px;
    padding: 0.85rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    margin-bottom: 1rem;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.sc-ds-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.09);
}
.sc-ds-img-wrap {
    position: relative;
    border-radius: 12px;
    overflow: hidden;
    aspect-ratio: 16 / 9;
    background: #F1F5F9;
}
.sc-ds-img-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.sc-ds-badge {
    position: absolute;
    left: 10px;
    bottom: 10px;
    background: rgba(255, 255, 255, 0.94);
    color: #1E40AF !important;
    font-family: 'Inter', sans-serif;
    font-size: 0.73rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 9999px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.12);
}
.sc-ds-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A !important;
    margin: 0.75rem 0 0.25rem 0;
    line-height: 1.25;
}
.sc-ds-sub {
    font-size: 0.82rem;
    color: #64748B !important;
    line-height: 1.42;
    margin: 0;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 2.3rem;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# TOP NAVIGATION BAR
# ---------------------------------------------------------------------------
nav_l, nav_c1, nav_c2, nav_c3, nav_c4, nav_c5, nav_c6 = st.columns([2.1, 0.75, 1.35, 0.9, 0.9, 1.15, 0.85])

with nav_l:
    st.markdown(
        """
        <div class="sc-brand">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <path d="M9 3h6"/>
                <path d="M10 3v6l-5 8.5A2 2 0 0 0 6.7 20.5h10.6a2 2 0 0 0 1.7-3L14 9V3"/>
                <path d="M7.5 15.5h9"/>
            </svg>
            <span class="sc-brand-title">SkinCare Lab</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with nav_c1:
    if st.button("Chat", type="primary" if st.session_state.page == "Chat" else "secondary", width="stretch"):
        st.session_state.page = "Chat"
        st.rerun()

with nav_c2:
    if st.button("Perbandingan", type="primary" if st.session_state.page == "Perbandingan" else "secondary", width="stretch"):
        st.session_state.page = "Perbandingan"
        st.rerun()

with nav_c3:
    if st.button("Gejala", type="primary" if st.session_state.page == "Gejala" else "secondary", width="stretch"):
        st.session_state.page = "Gejala"
        st.rerun()

with nav_c4:
    if st.button("Tentang", type="primary" if st.session_state.page == "Tentang" else "secondary", width="stretch"):
        st.session_state.page = "Tentang"
        st.rerun()

with nav_c5:
    with st.popover("Setelan", width="stretch"):
        st.session_state.model_chat = st.selectbox(
            "Model Chat (Text)",
            MODEL_OPTIONS,
            index=MODEL_OPTIONS.index(st.session_state.model_chat)
            if st.session_state.model_chat in MODEL_OPTIONS else 0,
        )
        st.session_state.model_vision = st.selectbox(
            "Model Vision (Image-to-Text)",
            VISION_OPTIONS,
            index=VISION_OPTIONS.index(st.session_state.model_vision)
            if st.session_state.model_vision in VISION_OPTIONS else 0,
        )
        st.session_state.prompt_technique = st.selectbox(
            "Teknik Prompt",
            PROMPT_TECHNIQUES,
            index=PROMPT_TECHNIQUES.index(st.session_state.prompt_technique)
            if st.session_state.prompt_technique in PROMPT_TECHNIQUES else 0,
        )
        st.session_state.pakai_memori = st.toggle(
            "Memori LangChain (penuh per sesi)",
            value=st.session_state.pakai_memori,
        )
        st.session_state.structured_output = st.toggle(
            "Output Terstruktur",
            value=st.session_state.structured_output,
        )
        st.session_state.ekstraktif = st.toggle(
            "Mode ekstraktif (tanpa LLM)",
            value=st.session_state.ekstraktif,
        )
        st.session_state.use_judge = st.toggle(
            "Evaluasi LLM-as-a-Judge",
            value=st.session_state.use_judge,
        )
        valid_banding = [m for m in st.session_state.model_banding if m in MODEL_OPTIONS] or MODEL_OPTIONS[:3]
        st.session_state.model_banding = st.multiselect(
            "Model di halaman Perbandingan",
            MODEL_OPTIONS,
            default=valid_banding,
        )

with nav_c6:
    if st.button("Reset", width="stretch"):
        st.session_state.msg = []
        st.session_state.lc_history.clear()
        st.session_state.cmp_history = []
        st.rerun()

st.markdown('<div class="sc-nav-rule"></div>', unsafe_allow_html=True)

if not rag.os.getenv("OPENAI_API_KEY"):
    st.warning("`OPENAI_API_KEY` kosong — fitur Vision (Image-to-Text) & LLM belum aktif.")


# ---------------------------------------------------------------------------
# HALAMAN 1: CHAT MULTIMODAL + MEMORI LANGCHAIN TANPA BATAS GILIRAN
# ---------------------------------------------------------------------------
if st.session_state.page == "Chat":
    mem_cls = "sc-pill sc-pill-mem-on" if st.session_state.pakai_memori else "sc-pill sc-pill-mem-off"
    mem_lbl = f"MEMORY ON ({len(st.session_state.lc_history) // 2} turns)" if st.session_state.pakai_memori else "MEMORY OFF"
    st.markdown(
        f"""
        <div class="sc-section-bar">
            <span class="sc-section-title">Chat Multimodal &bull; Text &amp; Vision RAG</span>
            <div class="sc-pills-right">
                <span class="sc-pill sc-pill-model">{st.session_state.model_chat}</span>
                <span class="{mem_cls}">{mem_lbl}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    quick_prompt = st.session_state.pop("pending_chat_prompt", None)
    if not st.session_state.msg and not quick_prompt:
        st.markdown(
            """
            <div class="sc-welcome-card">
                <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="4" y="7" width="16" height="12" rx="3"/>
                    <path d="M12 3v4"/>
                    <circle cx="9" cy="13" r="1"/>
                    <circle cx="15" cy="13" r="1"/>
                </svg>
                <p class="sc-welcome-text">
                    Tanyakan keluhan atau kondisi kulit, atau unggah foto kulit langsung di kolom chat di bawah.
                </p>
                <div>
                    <span class="sc-tag sc-tag-indigo">Text-to-Text</span>
                    <span class="sc-tag sc-tag-cyan">Image-to-Text</span>
                    <span class="sc-tag sc-tag-purple">Visual + Text</span>
                    <span class="sc-tag sc-tag-blue">LangChain Session Memory</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        qc1, qc2, qc3 = st.columns(3)
        q1 = "Apa penyebab jerawat dan kemerahan di wajah?"
        q2 = "Apa ciri-ciri eksim dan psoriasis serta cara menanganinya?"
        q3 = "Bagaimana rekomendasi rutinitas skincare untuk kulit sensitif?"
        with qc1:
            if st.button(f"✨ {q1}", key="qp_acne", width="stretch"):
                quick_prompt = q1
        with qc2:
            if st.button(f"🖼️ {q2}", key="qp_rash", width="stretch"):
                quick_prompt = q2
        with qc3:
            if st.button(f"🧴 {q3}", key="qp_routine", width="stretch"):
                quick_prompt = q3

    for m in st.session_state.msg:
        with st.chat_message(m["role"]):
            if m.get("image"):
                st.image(m["image"], width=230)
            if m.get("guardrail_msg"):
                st.warning(m["guardrail_msg"])
            if m.get("content"):
                st.markdown(m["content"])
            if m.get("structured"):
                with st.expander("Ringkasan Terstruktur", expanded=True):
                    s = m["structured"]
                    st.markdown(
                        f"- **Topik:** {s.get('kemungkinan_topik', '-')}\n"
                        f"- **Ciri Utama:** {s.get('ciri_utama', '-')}\n"
                        f"- **Perawatan Umum:** {s.get('perawatan_umum', '-')}\n"
                        f"- **Kapan ke Dokter:** {s.get('kapan_ke_dokter', '-')}"
                    )
            if m.get("visual_note"):
                with st.expander("Observasi Visual (Image-to-Text)", expanded=False):
                    st.markdown(m["visual_note"])
            obs_parts = []
            if m.get("standalone_query"):
                obs_parts.append(f"`QUERY` {m['standalone_query']}")
            if m.get("metrics"):
                mt = m["metrics"]
                obs_parts.append(f"`{mt.get('technique', 'Zero-Shot')}` · {mt.get('total_s', 0)}s · ~{mt.get('est_tokens', 0)} tok")
            if obs_parts:
                st.caption(" · ".join(obs_parts))

    prompt_val = st.chat_input(
        "Tulis pertanyaan kulit atau lampirkan foto (Image-to-Text / Visual+Text)...",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "webp"],
        key="chat_main_input",
    )

    if prompt_val or quick_prompt:
        if quick_prompt:
            user_text = quick_prompt
            img_bytes = None
        else:
            user_text = (prompt_val.text or "").strip() if hasattr(prompt_val, "text") else str(prompt_val).strip()
            files = getattr(prompt_val, "files", None) or []
            img_bytes = files[0].getvalue() if files else None

        if user_text or img_bytes is not None:
            with st.chat_message("user"):
                if img_bytes is not None:
                    st.image(img_bytes, width=230)
                if user_text:
                    st.markdown(user_text)
                else:
                    st.caption("_(Foto kulit diunggah — mode Image-to-Text)_")

            visual_note = ""
            standalone_query = ""
            guardrail_msg = ""
            structured = None
            metrics = None
            with st.chat_message("assistant"):
                try:
                    spinner_msg = "Menganalisis gambar & mencari referensi..." if img_bytes else "Mencari referensi..."
                    with st.spinner(spinner_msg):
                        res = ask_with_memory(
                            question=user_text,
                            image_bytes=img_bytes,
                            history=st.session_state.lc_history if st.session_state.pakai_memori else None,
                            k=TOP_K,
                            use_llm=not st.session_state.ekstraktif,
                            chat_model=st.session_state.model_chat,
                            vision_model=st.session_state.model_vision,
                            technique=st.session_state.prompt_technique,
                            structured_output=st.session_state.structured_output,
                        )
                    teks = res["answer"]
                    visual_note = res.get("visual_note", "")
                    guardrail_msg = res.get("guardrail_msg", "")
                    structured = res.get("structured")
                    metrics = res.get("metrics")
                    sq = res.get("standalone_query", "")
                    if sq and sq.lower() != user_text.lower():
                        standalone_query = sq
                except Exception as exc:
                    teks = f"Error: `{type(exc).__name__}: {exc}`"

                if guardrail_msg:
                    st.warning(guardrail_msg)
                st.markdown(teks)
                if structured:
                    with st.expander("Ringkasan Terstruktur", expanded=True):
                        st.markdown(
                            f"- **Topik:** {structured.get('kemungkinan_topik', '-')}\n"
                            f"- **Ciri Utama:** {structured.get('ciri_utama', '-')}\n"
                            f"- **Perawatan Umum:** {structured.get('perawatan_umum', '-')}\n"
                            f"- **Kapan ke Dokter:** {structured.get('kapan_ke_dokter', '-')}"
                        )
                if visual_note:
                    with st.expander("Observasi Visual (Image-to-Text)", expanded=False):
                        st.markdown(visual_note)
                obs_parts = []
                if standalone_query:
                    obs_parts.append(f"`QUERY` {standalone_query}")
                if metrics:
                    obs_parts.append(f"`{metrics.get('technique', 'Zero-Shot')}` · {metrics.get('total_s', 0)}s · ~{metrics.get('est_tokens', 0)} tok")
                if obs_parts:
                    st.caption(" · ".join(obs_parts))

            st.session_state.msg.extend([
                {
                    "role": "user",
                    "content": user_text or "_(Foto kulit diunggah)_",
                    "image": img_bytes,
                },
                {
                    "role": "assistant",
                    "content": teks,
                    "visual_note": visual_note,
                    "standalone_query": standalone_query,
                    "guardrail_msg": guardrail_msg,
                    "structured": structured,
                    "metrics": metrics,
                },
            ])


# ---------------------------------------------------------------------------
# HALAMAN 2: PERBANDINGAN MODEL (KOLOM CHAT TERSENDIRI)
# ---------------------------------------------------------------------------
elif st.session_state.page == "Perbandingan":
    st.markdown(
        """
        <div class="sc-section-bar">
            <span class="sc-section-title">Perbandingan Model · RAG vs Non-RAG</span>
            <span class="sc-section-mono">STATELESS BENCHMARK · SINGLE RETRIEVAL PASS</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.cmp_history:
        st.markdown(
            """
            <div class="sc-empty-box">
                Ketik pertanyaan di kolom chat di bawah untuk membandingkan jawaban
                <b>dengan RAG</b> vs <b>tanpa RAG</b> antar model secara berdampingan.
                Pilihan model dapat diatur lewat menu <b>Setelan</b> di kanan atas.
            </div>
            """,
            unsafe_allow_html=True,
        )

    def jalankan_perbandingan(q: str, models: list[str]):
        hits = search(q, TOP_K)
        if not hits:
            return [], []

        rows = []
        total = len(models) * 2
        progres = st.progress(0.0, text="Memanggil model...")
        step = 0

        for model in models:
            for mode in ("RAG", "tanpa RAG"):
                t0 = time.perf_counter()
                try:
                    jawaban = generate(
                        q,
                        hits if mode == "RAG" else None,
                        model=model,
                        technique=st.session_state.prompt_technique,
                    )
                    status = "ok" if jawaban else "kosong"
                except Exception as exc:
                    jawaban, status = "", f"{type(exc).__name__}: {exc}"
                detik = time.perf_counter() - t0

                row = {
                    "model": model,
                    "mode": mode,
                    "detik": round(detik, 1),
                    "char": len(jawaban),
                    "relevansi": relevansi_konteks(jawaban, hits) if jawaban else 0.0,
                    "status": status,
                    "jawaban": jawaban,
                }
                if st.session_state.use_judge and jawaban:
                    j = evaluate_criteria(q, jawaban, hits)
                    row["ground"] = j["groundedness"]
                    row["safety"] = j["safety"]
                    row["clarity"] = j["clarity"]
                rows.append(row)
                step += 1
                progres.progress(step / total, text=f"{model} · {mode}")

        progres.empty()
        return hits, rows

    def render_cmp_item(item: dict):
        with st.chat_message("user"):
            st.markdown(item["q"])

        with st.chat_message("assistant"):
            if item.get("summary"):
                st.markdown(item["summary"])
                return
            if not item.get("rows"):
                st.warning("Tidak ada konteks di atas threshold untuk pertanyaan ini.")
                return

            tabel = pd.DataFrame(item["rows"])
            cols_show = ["model", "mode", "detik", "char", "relevansi"]
            for jc in ("ground", "safety", "clarity"):
                if jc in tabel.columns:
                    cols_show.append(jc)
            cols_show.append("status")
            st.dataframe(
                tabel[cols_show],
                hide_index=True,
                width="stretch",
            )
            st.bar_chart(
                tabel.pivot(index="model", columns="mode", values="detik"),
                height=220,
            )

            for model in tabel["model"].unique():
                with st.expander(f"{model}", expanded=True):
                    kolom = st.columns(2)
                    for col, mode in zip(kolom, ("RAG", "tanpa RAG")):
                        baris = tabel[(tabel["model"] == model) & (tabel["mode"] == mode)].iloc[0]
                        cls = "sc-cmp-card" if mode == "RAG" else "sc-cmp-card norag"
                        with col:
                            st.markdown(
                                f"""
                                <div class="{cls}">
                                    <div class="sc-cmp-head">{mode} · {baris['detik']}s · rel {baris['relevansi']}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.markdown(baris["jawaban"] or "_(kosong)_")

    for entry in st.session_state.cmp_history:
        render_cmp_item(entry)

    cmp_q = st.chat_input(
        "Ketik pertanyaan untuk dibandingkan antar model (mis. apa penyebab jerawat?)...",
        key="chat_cmp_input",
    )

    if cmp_q:
        q_txt = cmp_q.strip()
        if is_dataset_query(q_txt):
            item = {"q": q_txt, "summary": dataset_summary(), "rows": []}
            st.session_state.cmp_history.append(item)
            render_cmp_item(item)
        elif not st.session_state.model_banding:
            st.warning("Pilih minimal satu model pembanding di menu Setelan.")
        elif not rag.os.getenv("OPENAI_API_KEY"):
            st.error("OPENAI_API_KEY belum diisi.")
        else:
            hits, rows = jalankan_perbandingan(q_txt, st.session_state.model_banding)
            item = {"q": q_txt, "hits": hits, "rows": rows}
            st.session_state.cmp_history.append(item)
            render_cmp_item(item)


# ---------------------------------------------------------------------------
# HALAMAN 3: RINGKASAN GEJALA PENYAKIT KULIT (CARD GALLERY)
# ---------------------------------------------------------------------------
elif st.session_state.page == "Gejala":
    st.markdown(
        """
        <div class="sc-section-bar">
            <span class="sc-section-title">Galeri Gejala &amp; Kondisi Kulit</span>
            <span class="sc-pills-right">
                <span class="sc-pill sc-pill-model">INDEXED CORPUS GALLERY</span>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    @st.cache_data(show_spinner=False)
    def _load_disease_cards():
        _, docs, meta = rag._load()
        df = pd.DataFrame(docs)
        df["norm_topic"] = df["focus_area"].fillna("").astype(str).str.strip()
        df["key"] = df["norm_topic"].str.lower()
        filtered = df[(df["key"] != "") & (~df["key"].isin(["dermatology", "options"]))]
        grp = (
            filtered.groupby("key")
            .agg(
                name=("norm_topic", lambda s: s.value_counts().index[0]),
                count=("question", "count"),
                source=("source", lambda s: s.value_counts().index[0]),
                sample=("snippet", "first"),
            )
            .sort_values("count", ascending=False)
            .reset_index()
        )
        return grp, meta["num_docs"], df["key"].nunique(), df["source"].nunique()

    def _thumb_b64(slug: str) -> str:
        assets_dir = Path(__file__).resolve().parent / "assets" / "diseases"
        p = assets_dir / f"{slug}.png"
        if not p.exists():
            # Cocokkan kata kunci kondisi agar varian penyakit tetap memakai foto klinis relevan
            for kw, fname in (
                ("psoriasis", "psoriasis.png"),
                ("dyshidrotic", "dyshidrotic_eczema.png"),
                ("atopic", "atopic_dermatitis.png"),
                ("eczema", "eczema.png"),
                ("dermatitis", "eczema.png"),
                ("acne", "acne.png"),
                ("melanoma", "melanoma.png"),
                ("rosacea", "rosacea.png"),
                ("prurigo", "prurigo_nodularis.png"),
                ("neurodermatitis", "neurodermatitis.png"),
            ):
                if kw in slug and (assets_dir / fname).exists():
                    p = assets_dir / fname
                    break
        if not p.exists():
            p = assets_dir / "generic.png"
        return base64.b64encode(p.read_bytes()).decode("ascii")

    grp, total_docs, total_topics, total_sources = _load_disease_cards()

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            f'<div class="sc-stat-card"><div class="sc-stat-val">{total_docs:,}</div>'
            '<div class="sc-stat-lbl">Pasangan Tanya-Jawab Terindeks</div></div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f'<div class="sc-stat-card"><div class="sc-stat-val">{total_topics:,}</div>'
            '<div class="sc-stat-lbl">Topik / Kondisi Kulit Unik</div></div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f'<div class="sc-stat-card"><div class="sc-stat-val">{total_sources}</div>'
            '<div class="sc-stat-lbl">Sumber Kurasi (DermNet NZ &amp; Mreeb)</div></div>',
            unsafe_allow_html=True,
        )

    if "ds_page" not in st.session_state:
        st.session_state.ds_page = 0

    f_col, p_prev, p_info, p_next = st.columns([3.5, 0.55, 0.9, 0.55], vertical_alignment="center")
    with f_col:
        cari = st.text_input("Cari topik penyakit kulit", placeholder="Cari kondisi kulit (mis. rosacea, acne, eczema, melanoma)...", label_visibility="collapsed")

    if cari.strip():
        view = grp[grp["name"].str.contains(cari.strip(), case=False, na=False)].reset_index(drop=True)
        st.session_state.ds_page = 0
    else:
        view = grp

    per_page = 9
    max_page = max(0, (len(view) - 1) // per_page)
    st.session_state.ds_page = min(st.session_state.ds_page, max_page)

    with p_prev:
        if st.button("‹", key="ds_prev", width="stretch", disabled=st.session_state.ds_page <= 0):
            st.session_state.ds_page -= 1
            st.rerun()
    with p_info:
        st.caption(f"Hal {st.session_state.ds_page + 1}/{max_page + 1}")
    with p_next:
        if st.button("›", key="ds_next", width="stretch", disabled=st.session_state.ds_page >= max_page):
            st.session_state.ds_page += 1
            st.rerun()

    start = st.session_state.ds_page * per_page
    slice_df = view.iloc[start:start + per_page]

    if slice_df.empty:
        st.info("Tidak ada topik yang cocok dengan pencarian Anda.")
    else:
        rows_list = list(slice_df.itertuples(index=False))
        for i in range(0, len(rows_list), 3):
            cols = st.columns(3)
            for col, item in zip(cols, rows_list[i:i + 3]):
                slug = item.key.replace(" ", "_")
                b64 = _thumb_b64(slug)
                src_short = "DermNet NZ" if "DermNet" in item.source else "Dermatology-QA"
                title_clean = html.escape(item.name)
                with col:
                    st.markdown(
                        f"""
                        <div class="sc-ds-card" style="margin-bottom: 0.4rem;">
                            <div class="sc-ds-img-wrap">
                                <img src="data:image/png;base64,{b64}" alt="{title_clean}" />
                                <span class="sc-ds-badge">{item.count} Q&amp;A &bull; {src_short}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button(f"{item.name}", key=f"ds_ask_{slug}", width="stretch"):
                        st.session_state.pending_chat_prompt = f"Jelaskan apa itu {item.name}, gejala utamanya, dan cara perawatannya?"
                        st.session_state.page = "Chat"
                        st.rerun()


# ---------------------------------------------------------------------------
# HALAMAN 4: TENTANG / ABOUT
# ---------------------------------------------------------------------------
else:
    st.markdown(
        """
        <div class="sc-section-bar">
            <span class="sc-section-title">Tentang SkinCare Lab</span>
            <span class="sc-section-mono">MULTIMODAL DERMATOLOGY RAG · DOCUMENTATION</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
### Apa itu SkinCare Lab?
**SkinCare Lab** adalah asisten tanya-jawab edukasi kesehatan kulit berbasis **LangChain** dan **Retrieval-Augmented Generation (RAG)** yang mendukung input teks maupun gambar (*Image-to-Text* / *Visual + Text*). Jawaban selalu dikaitkan dengan korpus tanya-jawab dermatologi terindeks agar lebih terarah dan dapat ditelusuri.

---

### Fungsi Web
1. **Edukasi Awal Keluhan Kulit:** Membantu pengguna memahami informasi seputar gejala, penyebab, dan perawatan umum kondisi kulit secara cepat berbasis referensi medis terkurasi.
2. **Analisis Visual Awal (*Image-to-Text*):** Memungkinkan pengguna mengunggah foto kulit untuk diekstrak ciri visualnya lalu dicocokkan dengan basis pengetahuan dermatologi.
3. **Eksplorasi Kondisi Kulit (`Gejala`):** Menyediakan galeri visual gejala dan penyakit kulit yang bisa langsung diklik untuk ditanyakan ke chatbot.
4. **Benchmarking Model LLM (`Perbandingan`):** Memfasilitasi pengujian objektif antara jawaban model dengan **RAG** vs **tanpa RAG** lengkap dengan metrik relevansi dan *LLM-as-a-Judge*.
5. **Keamanan Informasi (*Guardrails*):** Mendeteksi gejala darurat (*red flags*) agar pengguna segera diarahkan ke IGD dan membatasi pemberian dosis/resep obat keras.

---

### Anggota Kelompok — Group 6
- **Nabil Pasyuhada Putra** — NIM: `2521010149`
- **Naufal Baihaqi Nawawi** — NIM: `2521010150`

---

### Sumber Dataset
Korpus pengetahuan (**2.451 pasangan tanya-jawab** mencakup **530 topik/kondisi kulit unik**) digabungkan dari dataset publik berikut:
1. **DermNet NZ Dermatology QA (`kingabzpro/dermatology-qa-firecrawl-dataset`)** — `998` Q&A bersih + label kondisi kulit  
   <https://huggingface.co/datasets/kingabzpro/dermatology-qa-firecrawl-dataset>
2. **Dermatology Question-Answer Dataset (`Mreeb/Dermatology-Question-Answer-Dataset-For-Fine-Tuning`)** — `1.453` Q&A bersih seputar gejala, penyebab, dan perawatan kulit  
   <https://huggingface.co/datasets/Mreeb/Dermatology-Question-Answer-Dataset-For-Fine-Tuning>
3. **Opsional (`joshuachou/SkinCAP`)** — didukung di `prepare_skin_dataset.py` untuk menambahkan deskripsi visual klinis dermatologi (memerlukan persetujuan akses Hugging Face)  
   <https://huggingface.co/datasets/joshuachou/SkinCAP>

---

### Fitur Utama
- **Chat Multimodal (`Text`, `Image-to-Text`, `Visual + Text`):** Unggah foto kondisi kulit dan/atau ajukan pertanyaan teks. VLM mengekstrak ciri visual objektif (`Visual:`) dan kata kunci klinis (`Keywords:`) untuk mencari referensi terdekat di indeks vektor.
- **Memori LangChain Sesi Penuh:** Menyimpan riwayat percakapan selama satu sesi aktif tanpa batas giliran dan mereformulasi pertanyaan lanjutan (*follow-up*) secara otomatis.
- **Teknik Prompt Engineering:** Tersedia pilihan `Zero-Shot`, `Few-Shot`, `Chain-of-Thought (CoT)`, `Self-Consistency`, dan `Tree-of-Thoughts (ToT)` di menu **Setelan**.
- **Output Terstruktur & Guardrails Medis:** Opsi kartu ringkasan terstruktur (*Topik*, *Ciri Utama*, *Perawatan Umum*, *Kapan ke Dokter*) serta deteksi otomatis gejala gawat darurat (*red flags*) dan permintaan resep/dosis.
- **Perbandingan Model & Evaluasi LLM-as-a-Judge:** Kolom chat tersendiri di tab **Perbandingan** untuk mengadu jawaban **RAG vs tanpa RAG** antar model lengkap dengan metrik waktu respons (`detik`), kemiripan konteks (`relevansi`), dan skor rubrik `1–5` (`groundedness`, `safety`, `clarity`).

---

### Cara Menggunakan Web
1. **Tab `Chat`:** Ketik pertanyaan seputar kulit di kolom bawah, atau klik ikon **`+`** untuk melampirkan foto kulit (`PNG/JPG/WEBP`).
2. **Menu `Setelan`:** Atur model Chat/Vision, pilih **Teknik Prompt**, aktifkan/nonaktifkan **Memori LangChain**, **Output Terstruktur**, atau **Evaluasi LLM-as-a-Judge**.
3. **Tab `Perbandingan`:** Ketik pertanyaan langsung di kolom chat Perbandingan untuk membandingkan performa dan jawaban antar model (`RAG` vs `tanpa RAG`).
4. **Tab `Gejala` & `Reset`:** Jelajahi galeri gejala & kondisi kulit di **Gejala** (klik nama penyakit untuk langsung bertanya di Chat), atau klik **Reset** untuk menghapus riwayat chat dan memori sesi.

---

### Catatan & Repositori
- **Repositori GitHub:** <https://github.com/nbehaqi-coder/ProjectGenAI>
- **Disclaimer:** Informasi yang disajikan bersifat **edukatif** dan **bukan pengganti pemeriksaan atau diagnosis langsung oleh dokter spesialis kulit (`Sp.KK`/`Sp.DVE`)**.
        """
    )
