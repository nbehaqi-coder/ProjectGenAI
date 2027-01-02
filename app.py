import base64
import html
import json
import os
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
from rag import TOP_K, ask_with_memory

# Model terbaik berdasarkan hasil benchmark nyata (RAG relevansi tertinggi: 0.683)
BEST_CHAT_MODEL = "gemini-4-hydrogen"
BEST_VISION_MODEL = "gemini-4-hydrogen"

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets" / "diseases"
BENCHMARK_FILE = BASE_DIR / "data" / "benchmark_results.json"

REFERENCE_8 = [
    ("Rosacea", "rosacea.png", "140 Q&A"),
    ("Melanoma", "melanoma.png", "131 Q&A"),
    ("Acne", "acne.png", "92 Q&A"),
    ("Psoriasis", "psoriasis.png", "68 Q&A"),
    ("Atopic dermatitis", "atopic_dermatitis.png", "53 Q&A"),
    ("Eczema", "eczema.png", "49 Q&A"),
    ("Dyshidrotic eczema", "dyshidrotic_eczema.png", "26 Q&A"),
    ("Prurigo Nodularis", "prurigo_nodularis.png", "25 Q&A"),
]

st.set_page_config(
    page_title="SkinCare Lab. — Multimodal Dermatology AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_name" not in st.session_state:
    st.session_state.user_name = ""
if "page" not in st.session_state:
    st.session_state.page = "Fitur Utama"
if "msg" not in st.session_state:
    st.session_state.msg = []
if "lc_history" not in st.session_state:
    st.session_state.lc_history = []


def _thumb_b64(fname: str) -> str:
    p = ASSETS_DIR / fname
    if not p.exists():
        p = ASSETS_DIR / "generic.png"
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _load_benchmark() -> tuple[str, pd.DataFrame]:
    if BENCHMARK_FILE.exists():
        data = json.loads(BENCHMARK_FILE.read_text(encoding="utf-8"))
        return data.get("query", ""), pd.DataFrame(data.get("rows", []))
    return "", pd.DataFrame()


def _reset_chat_session():
    st.session_state.msg = []
    st.session_state.lc_history = []


# ---------------------------------------------------------------------------
# OBSIDIAN GLASSMORPHISM CSS (INSPIRED BY KREATIVA GEMINI LANDING PAGE)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root {
    --bg: #050507;
    --glass: rgba(18, 18, 22, 0.72);
    --border: rgba(255, 255, 255, 0.08);
    --violet: #7C3AED;
    --indigo: #6366F1;
    --fuchsia: #E879F9;
    --text: #FFFFFF;
    --muted: #A1A1AA;
    color-scheme: dark !important;
}

/* Hide default Streamlit chrome */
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
    background-color: #050507 !important;
    color: #FFFFFF !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background-image:
        radial-gradient(circle at 20% 10%, rgba(124, 58, 237, 0.16), transparent 42%),
        radial-gradient(circle at 82% 18%, rgba(232, 121, 249, 0.10), transparent 36%),
        linear-gradient(rgba(255, 255, 255, 0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.025) 1px, transparent 1px) !important;
    background-size: auto, auto, 40px 40px, 40px 40px !important;
}

.block-container {
    max-width: 1120px !important;
    padding-top: 1.1rem !important;
    padding-bottom: 5.5rem !important;
}

/* Global typography contrast */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
label,
[data-testid="stWidgetLabel"] p {
    color: #E4E4E7 !important;
}

/* Navbar & general buttons */
div.stButton > button {
    border-radius: 9999px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    white-space: nowrap !important;
    transition: all 0.2s ease !important;
}

div.stButton > button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.03) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    color: #D4D4D8 !important;
    padding: 0.44rem 0.95rem !important;
}

div.stButton > button[kind="secondary"]:hover {
    background: rgba(124, 58, 237, 0.14) !important;
    border-color: rgba(167, 139, 250, 0.45) !important;
    color: #FFFFFF !important;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #7C3AED 0%, #6366F1 100%) !important;
    border: 1px solid rgba(167, 139, 250, 0.4) !important;
    color: #FFFFFF !important;
    padding: 0.44rem 1.05rem !important;
    box-shadow: 0 8px 24px rgba(124, 58, 237, 0.28) !important;
}

div.stButton > button[kind="primary"] p,
div.stButton > button[kind="primary"] span {
    color: #FFFFFF !important;
}

div.stButton > button[kind="primary"]:hover {
    filter: brightness(1.08) !important;
}

/* Inputs & Chat input */
div[data-baseweb="input"] > div,
[data-testid="stTextInput"] input {
    background-color: rgba(18, 18, 22, 0.9) !important;
    color: #FFFFFF !important;
    border-radius: 9999px !important;
    border-color: rgba(255, 255, 255, 0.14) !important;
}

[data-testid="stChatInput"] {
    background: rgba(18, 18, 22, 0.92) !important;
    border: 1px solid rgba(139, 92, 246, 0.38) !important;
    border-radius: 18px !important;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.45) !important;
}

[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
    background: transparent !important;
    color: #FFFFFF !important;
}

[data-testid="stChatInput"] textarea {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #A78BFA !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #A1A1AA !important;
    -webkit-text-fill-color: #A1A1AA !important;
}

[data-testid="stChatInputSubmitButton"] {
    background: linear-gradient(135deg, #7C3AED, #6366F1) !important;
    border-radius: 9999px !important;
    color: #FFFFFF !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: rgba(18, 18, 22, 0.78) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    padding: 1rem 1.2rem !important;
    margin-bottom: 0.75rem !important;
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: rgba(124, 58, 237, 0.14) !important;
    border-color: rgba(167, 139, 250, 0.28) !important;
}

/* Custom Brand & Glass Components */
.kl-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 2px 0;
}
.kl-logo {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, #7C3AED, #D946EF);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 16px rgba(124, 58, 237, 0.4);
}
.kl-wordmark {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 1.15rem;
    color: #FFFFFF;
    letter-spacing: -0.02em;
}
.kl-nav-line {
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
    margin: 0.45rem 0 1.4rem 0;
}
.kl-hero {
    text-align: center;
    padding: 2.2rem 1rem 1.8rem 1rem;
}
.kl-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 9999px;
    background: rgba(124, 58, 237, 0.12);
    border: 1px solid rgba(167, 139, 250, 0.28);
    color: #DDD6FE;
    font-size: 0.78rem;
    font-weight: 500;
    margin-bottom: 1.25rem;
}
.kl-dot {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    background: #A78BFA;
    box-shadow: 0 0 10px #A78BFA;
}
.kl-h1 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: clamp(2.2rem, 4.8vw, 3.65rem);
    line-height: 1.08;
    letter-spacing: -0.03em;
    color: #FFFFFF;
    margin: 0;
}
.kl-grad {
    background: linear-gradient(90deg, #A78BFA 0%, #E879F9 50%, #818CF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.kl-sub {
    max-width: 640px;
    margin: 1rem auto 0 auto;
    color: #A1A1AA;
    font-size: 1rem;
    line-height: 1.65;
}
.kl-eyebrow {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #A78BFA;
    margin-bottom: 0.35rem;
}
.kl-h2 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 1.9rem;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    margin: 0 0 0.45rem 0;
}
.kl-card {
    background: rgba(18, 18, 22, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 22px;
    padding: 1.35rem 1.45rem;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.32);
    margin-bottom: 1rem;
    height: 100%;
}
.kl-card-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 1.12rem;
    color: #FFFFFF;
    margin: 0.6rem 0 0.4rem 0;
}
.kl-card-text {
    color: #A1A1AA;
    font-size: 0.89rem;
    line-height: 1.55;
    margin: 0;
}
.kl-icon-box {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: rgba(124, 58, 237, 0.18);
    border: 1px solid rgba(167, 139, 250, 0.25);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.1rem;
}
.kl-kpi {
    background: rgba(18, 18, 22, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px;
    padding: 1.1rem 1.2rem;
    text-align: center;
    margin-bottom: 1rem;
}
.kl-kpi-val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 1.7rem;
    background: linear-gradient(90deg, #A78BFA, #E879F9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.kl-kpi-lbl {
    font-size: 0.8rem;
    color: #A1A1AA;
    margin-top: 2px;
}
.kl-ref-card {
    background: rgba(18, 18, 22, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    padding: 0.75rem;
    margin-bottom: 1rem;
}
.kl-ref-img {
    position: relative;
    border-radius: 13px;
    overflow: hidden;
    aspect-ratio: 16 / 10;
    background: #18181B;
}
.kl-ref-img img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.kl-ref-pill {
    position: absolute;
    left: 8px;
    bottom: 8px;
    background: rgba(5, 5, 7, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: #E4E4E7;
    font-size: 0.7rem;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 9999px;
}
.kl-ref-name {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 0.98rem;
    color: #FFFFFF;
    margin: 0.65rem 0.25rem 0.2rem 0.25rem;
}
.kl-user-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.3);
    color: #6EE7B7;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 6px 14px;
    border-radius: 9999px;
}
.kl-footer {
    border-top: 1px solid rgba(255, 255, 255, 0.07);
    margin-top: 2.5rem;
    padding-top: 1.25rem;
    text-align: center;
    color: #71717A;
    font-size: 0.8rem;
}
.kl-chip {
    display: inline-block;
    font-size: 0.72rem;
    padding: 3px 10px;
    border-radius: 9999px;
    background: rgba(124, 58, 237, 0.14);
    border: 1px solid rgba(167, 139, 250, 0.28);
    color: #DDD6FE;
    margin: 8px 6px 0 0;
}
</style>
""", unsafe_allow_html=True)

BRAND_HTML = """
<div class="kl-brand">
    <div class="kl-logo">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <polygon points="12 2 2 7 12 12 22 7 12 2"/>
            <polyline points="2 17 12 22 22 17"/>
            <polyline points="2 12 12 17 22 12"/>
        </svg>
    </div>
    <span class="kl-wordmark">SkinCare Lab.</span>
</div>
"""


# ===========================================================================
# MODE 1: SUDAH LOGIN -> LANGSUNG CHAT SAJA (TANPA FITUR TAMBAHAN, BEST MODEL)
# ===========================================================================
if st.session_state.logged_in:
    c_brand, c_user, c_out = st.columns([4.0, 1.5, 0.9], vertical_alignment="center")
    with c_brand:
        st.markdown(BRAND_HTML, unsafe_allow_html=True)
    with c_user:
        u_safe = html.escape(st.session_state.user_name or "Pengguna")
        st.markdown(
            f'<div style="text-align:right;"><span class="kl-user-pill">● {u_safe}</span></div>',
            unsafe_allow_html=True,
        )
    with c_out:
        if st.button("Logout", key="btn_logout", width="stretch"):
            _reset_chat_session()
            st.session_state.logged_in = False
            st.session_state.user_name = ""
            st.session_state.page = "Fitur Utama"
            st.rerun()

    st.markdown('<div class="kl-nav-line"></div>', unsafe_allow_html=True)

    if not rag.os.getenv("OPENAI_API_KEY"):
        st.warning("`OPENAI_API_KEY` belum diisi di environment / Streamlit Secrets.")

    if not st.session_state.msg:
        st.markdown(
            """
            <div class="kl-card" style="text-align:center; padding:1.8rem 1.4rem; margin-bottom:1.2rem;">
                <div class="kl-eyebrow">Asisten Dermatologi AI</div>
                <div class="kl-card-title" style="font-size:1.35rem;">Tanyakan Kondisi Kulit atau Unggah Foto</div>
                <p class="kl-card-text">
                    Kirim pertanyaan seputar gejala &amp; perawatan kulit, atau lampirkan foto kulit langsung pada kolom chat di bawah.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for m in st.session_state.msg:
        with st.chat_message(m["role"]):
            if m.get("image"):
                st.image(m["image"], width=230)
            if m.get("guardrail_msg"):
                st.warning(m["guardrail_msg"])
            if m.get("content"):
                st.markdown(m["content"])

    prompt_val = st.chat_input(
        "Tulis pertanyaan kulit atau lampirkan foto...",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "webp"],
        key="chat_logged_in_input",
    )

    if prompt_val:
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
                    st.caption("_(Foto kulit diunggah)_")

            guardrail_msg = ""
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Menganalisis..." if img_bytes else "Mencari jawaban..."):
                        res = ask_with_memory(
                            question=user_text,
                            image_bytes=img_bytes,
                            history=st.session_state.lc_history,
                            k=TOP_K,
                            use_llm=True,
                            chat_model=BEST_CHAT_MODEL,
                            vision_model=BEST_VISION_MODEL,
                            technique="Zero-Shot",
                            structured_output=False,
                        )
                    teks = res["answer"]
                    guardrail_msg = res.get("guardrail_msg", "")
                except Exception as exc:
                    teks = f"Maaf, terjadi kendala: `{type(exc).__name__}: {exc}`"

                if guardrail_msg:
                    st.warning(guardrail_msg)
                st.markdown(teks)

            st.session_state.msg.extend([
                {
                    "role": "user",
                    "content": user_text or "_(Foto kulit diunggah)_",
                    "image": img_bytes,
                },
                {
                    "role": "assistant",
                    "content": teks,
                    "guardrail_msg": guardrail_msg,
                },
            ])


# ===========================================================================
# MODE 2: BELUM LOGIN -> LANDING PAGE (KREATIVA DARK GLASSMORPHISM)
# ===========================================================================
else:
    n_brand, n1, n2, n3, n4, n_login = st.columns([2.5, 1.05, 0.95, 1.0, 0.8, 1.1], vertical_alignment="center")
    with n_brand:
        st.markdown(BRAND_HTML, unsafe_allow_html=True)
    with n1:
        if st.button("Fitur Utama", type="primary" if st.session_state.page == "Fitur Utama" else "secondary", width="stretch"):
            st.session_state.page = "Fitur Utama"
            st.rerun()
    with n2:
        if st.button("Reference", type="primary" if st.session_state.page == "Reference" else "secondary", width="stretch"):
            st.session_state.page = "Reference"
            st.rerun()
    with n3:
        if st.button("Benchmark", type="primary" if st.session_state.page == "Benchmark" else "secondary", width="stretch"):
            st.session_state.page = "Benchmark"
            st.rerun()
    with n4:
        if st.button("About", type="primary" if st.session_state.page == "About" else "secondary", width="stretch"):
            st.session_state.page = "About"
            st.rerun()
    with n_login:
        if st.button("Masuk", type="primary" if st.session_state.page == "Login" else "secondary", key="nav_login", width="stretch"):
            st.session_state.page = "Login"
            st.rerun()

    st.markdown('<div class="kl-nav-line"></div>', unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # 1. FITUR UTAMA (HERO + BENTO GRID + KPI)
    # -----------------------------------------------------------------------
    if st.session_state.page == "Fitur Utama":
        st.markdown(
            """
            <div class="kl-hero">
                <div class="kl-badge"><span class="kl-dot"></span> Baru: SkinCare Lab Multimodal AI &rarr;</div>
                <h1 class="kl-h1">Analisis Kondisi Kulit<br><span class="kl-grad">Lebih Cepat &amp; Terarah.</span></h1>
                <p class="kl-sub">
                    Satu asisten AI terpadu untuk edukasi kesehatan kulit berbasis teks dan foto.
                    Didukung Retrieval-Augmented Generation (RAG), analisis visual Image-to-Text,
                    serta memori percakapan LangChain.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        _, cta_c, _ = st.columns([1.6, 1.2, 1.6])
        with cta_c:
            if st.button("✦ Mulai Chat Sekarang", type="primary", key="hero_cta", width="stretch"):
                st.session_state.page = "Login"
                st.rerun()

        st.markdown("<div style='height:2rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div style="text-align:center; margin-bottom:1.25rem;">
                <div class="kl-eyebrow">Arsitektur Modern</div>
                <h2 class="kl-h2">Dirancang untuk Edukasi Kulit Tanpa Hambatan</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )

        b1, b2 = st.columns([1.65, 1.0])
        with b1:
            st.markdown(
                """
                <div class="kl-card">
                    <div class="kl-icon-box">🧠</div>
                    <div class="kl-card-title">Multimodal Image-to-Text &amp; Visual RAG</div>
                    <p class="kl-card-text">
                        Unggah foto kondisi kulit dengan atau tanpa pertanyaan. Vision-Language Model mengekstrak
                        ciri visual objektif dan kata kunci klinis lalu mencocokkannya dengan basis pengetahuan dermatologi.
                    </p>
                    <div>
                        <span class="kl-chip">Text-to-Text</span>
                        <span class="kl-chip">Image-to-Text</span>
                        <span class="kl-chip">Visual + Text</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with b2:
            st.markdown(
                """
                <div class="kl-card">
                    <div class="kl-icon-box">⚡</div>
                    <div class="kl-card-title">Model Terbaik Terkunci</div>
                    <p class="kl-card-text">
                        Setelah login, sesi chat langsung memakai model unggulan <b>gemini-4-hydrogen</b>
                        dengan fallback otomatis untuk respons cepat &amp; akurat.
                    </p>
                    <div class="kl-kpi-val" style="text-align:left; margin-top:0.75rem; font-size:1.45rem;">0.683</div>
                    <div class="kl-kpi-lbl" style="text-align:left;">Skor Relevansi RAG Tertinggi</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        b3, b4 = st.columns([1.0, 1.65])
        with b3:
            st.markdown(
                """
                <div class="kl-card">
                    <div class="kl-icon-box">🛡️</div>
                    <div class="kl-card-title">Guardrails Medis</div>
                    <p class="kl-card-text">
                        Mendeteksi gejala gawat darurat secara otomatis untuk mengarahkan pengguna ke IGD dan membatasi
                        permintaan resep obat keras atau dosis.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with b4:
            st.markdown(
                """
                <div class="kl-card">
                    <div class="kl-icon-box">💬</div>
                    <div class="kl-card-title">LangChain Full-Session Memory</div>
                    <p class="kl-card-text">
                        Riwayat percakapan dipertahankan penuh selama Anda login sehingga pertanyaan lanjutan
                        (seperti <i>"cara mencegahnya?"</i>) otomatis nyambung, lalu kereset bersih saat Logout.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        for col, val, lbl in [
            (k1, "2,451", "Pasangan Q&A Terindeks"),
            (k2, "530", "Topik Kondisi Kulit"),
            (k3, "8.3s", "Latensi Model Terbaik"),
            (k4, "2", "Sumber Kurasi Medis"),
        ]:
            with col:
                st.markdown(
                    f'<div class="kl-kpi"><div class="kl-kpi-val">{val}</div><div class="kl-kpi-lbl">{lbl}</div></div>',
                    unsafe_allow_html=True,
                )

    # -----------------------------------------------------------------------
    # 2. REFERENCE (8 PENYAKIT & GAMBARNYA)
    # -----------------------------------------------------------------------
    elif st.session_state.page == "Reference":
        st.markdown(
            """
            <div style="text-align:center; margin-bottom:1.5rem;">
                <div class="kl-eyebrow">Clinical Visual Reference</div>
                <h2 class="kl-h2">8 Referensi Kondisi Kulit Utama</h2>
                <p class="kl-sub">Contoh kondisi kulit teratas yang tersedia dalam korpus pengetahuan DermNet NZ &amp; Dermatology-QA.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for i in range(0, len(REFERENCE_8), 4):
            cols = st.columns(4)
            for col, (name, fname, badge) in zip(cols, REFERENCE_8[i:i + 4]):
                b64 = _thumb_b64(fname)
                with col:
                    st.markdown(
                        f"""
                        <div class="kl-ref-card">
                            <div class="kl-ref-img">
                                <img src="data:image/png;base64,{b64}" alt="{html.escape(name)}" />
                                <span class="kl-ref-pill">{badge}</span>
                            </div>
                            <div class="kl-ref-name">{html.escape(name)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # -----------------------------------------------------------------------
    # 3. BENCHMARK (LANGSUNG TABEL HASIL PERBANDINGAN)
    # -----------------------------------------------------------------------
    elif st.session_state.page == "Benchmark":
        st.markdown(
            """
            <div style="text-align:center; margin-bottom:1.35rem;">
                <div class="kl-eyebrow">Model Evaluation</div>
                <h2 class="kl-h2">Benchmark RAG vs Tanpa RAG</h2>
                <p class="kl-sub">Hasil pengujian nyata pada konteks retrieval yang sama di korpus penyakit kulit.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        bench_q, df_b = _load_benchmark()
        if df_b.empty:
            st.info("File hasil benchmark belum tersedia.")
        else:
            bk1, bk2, bk3 = st.columns(3)
            best_row = df_b[df_b["mode"] == "RAG"].sort_values("relevansi", ascending=False).iloc[0]
            with bk1:
                st.markdown(
                    f'<div class="kl-kpi"><div class="kl-kpi-val" style="font-size:1.3rem;">{best_row["model"]}</div>'
                    '<div class="kl-kpi-lbl">Model Terbaik (Aktif di Chat)</div></div>',
                    unsafe_allow_html=True,
                )
            with bk2:
                st.markdown(
                    f'<div class="kl-kpi"><div class="kl-kpi-val">{best_row["relevansi"]:.3f}</div>'
                    '<div class="kl-kpi-lbl">Skor Relevansi RAG Tertinggi</div></div>',
                    unsafe_allow_html=True,
                )
            with bk3:
                st.markdown(
                    f'<div class="kl-kpi"><div class="kl-kpi-val">{best_row["detik"]}s</div>'
                    '<div class="kl-kpi-lbl">Waktu Respons Model Terbaik</div></div>',
                    unsafe_allow_html=True,
                )

            if bench_q:
                st.caption(f"Pertanyaan uji: **\"{bench_q}\"** · Top-K = `{TOP_K}` · 5 dokumen konteks sama untuk semua model.")

            st.dataframe(
                df_b[["model", "mode", "detik", "char", "relevansi", "status"]],
                hide_index=True,
                width="stretch",
            )

            bc1, bc2 = st.columns(2)
            with bc1:
                st.markdown("**Relevansi Konteks (lebih tinggi lebih baik)**")
                st.bar_chart(df_b.pivot(index="model", columns="mode", values="relevansi"), height=250)
            with bc2:
                st.markdown("**Waktu Respons / Detik (lebih rendah lebih baik)**")
                st.bar_chart(df_b.pivot(index="model", columns="mode", values="detik"), height=250)

    # -----------------------------------------------------------------------
    # 4. ABOUT
    # -----------------------------------------------------------------------
    elif st.session_state.page == "About":
        st.markdown(
            """
            <div style="text-align:center; margin-bottom:1.35rem;">
                <div class="kl-eyebrow">Tentang Proyek</div>
                <h2 class="kl-h2">SkinCare Lab. — Group 6</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )

        a1, a2 = st.columns(2)
        with a1:
            st.markdown(
                """
                <div class="kl-card">
                    <div class="kl-card-title">Fungsi Web</div>
                    <p class="kl-card-text">
                        &bull; Edukasi awal keluhan kulit berbasis referensi medis terkurasi.<br>
                        &bull; Analisis visual awal foto kulit (<b>Image-to-Text</b> &amp; <b>Visual + Text RAG</b>).<br>
                        &bull; Eksplorasi <b>Reference</b> visual kondisi kulit utama.<br>
                        &bull; Transparansi evaluasi model lewat tabel <b>Benchmark</b> RAG vs Non-RAG.<br>
                        &bull; <b>Guardrails medis</b> untuk mendeteksi gejala gawat darurat.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with a2:
            st.markdown(
                """
                <div class="kl-card">
                    <div class="kl-card-title">Anggota Kelompok — Group 6</div>
                    <p class="kl-card-text" style="font-size:0.95rem;">
                        &bull; <b>Nabil Pasyuhada Putra</b> — NIM: <code>2521010149</code><br>
                        &bull; <b>Naufal Baihaqi Nawawi</b> — NIM: <code>2521010150</code>
                    </p>
                    <div class="kl-card-title" style="margin-top:1.1rem;">Sumber Dataset</div>
                    <p class="kl-card-text">
                        &bull; <a href="https://huggingface.co/datasets/kingabzpro/dermatology-qa-firecrawl-dataset" target="_blank" style="color:#A78BFA;">DermNet NZ (kingabzpro)</a> — 998 Q&amp;A<br>
                        &bull; <a href="https://huggingface.co/datasets/Mreeb/Dermatology-Question-Answer-Dataset-For-Fine-Tuning" target="_blank" style="color:#A78BFA;">Dermatology-QA (Mreeb)</a> — 1.453 Q&amp;A<br>
                        &bull; Opsional: <a href="https://huggingface.co/datasets/joshuachou/SkinCAP" target="_blank" style="color:#A78BFA;">SkinCAP</a>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="kl-card" style="margin-top:0.5rem;">
                <div class="kl-card-title">Repositori &amp; Disclaimer</div>
                <p class="kl-card-text">
                    Repositori GitHub: <a href="https://github.com/nbehaqi-coder/ProjectGenAI" target="_blank" style="color:#A78BFA;">github.com/nbehaqi-coder/ProjectGenAI</a><br>
                    Informasi pada web ini bersifat <b>edukatif</b> dan <b>bukan pengganti diagnosis langsung oleh dokter spesialis kulit (Sp.KK/Sp.DVE)</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # 5. LOGIN -> MASUK LANGSUNG KE CHAT BERSIH
    # -----------------------------------------------------------------------
    else:
        _, mid, _ = st.columns([1.2, 1.5, 1.2])
        with mid:
            st.markdown(
                """
                <div class="kl-card" style="text-align:center; padding:1.8rem 1.6rem 1rem 1.6rem; margin-bottom:1rem;">
                    <div class="kl-eyebrow">Akses Asisten</div>
                    <div class="kl-card-title" style="font-size:1.5rem;">Masuk ke SkinCare Lab.</div>
                    <p class="kl-card-text">Masukkan nama/email dan password untuk memulai sesi chat privat. Memori otomatis kereset saat Anda Logout.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.form("login_form"):
                uname = st.text_input("Nama / Email", placeholder="mis. naufal@student.ui.ac.id")
                upass = st.text_input("Password", type="password", placeholder="••••••••")
                submitted = st.form_submit_button("Masuk ke Chat", type="primary", width="stretch")
                if submitted:
                    if not uname.strip() or not upass.strip():
                        st.error("Mohon isi nama/email dan password.")
                    else:
                        _reset_chat_session()
                        st.session_state.logged_in = True
                        st.session_state.user_name = uname.strip()
                        st.rerun()

    st.markdown(
        '<div class="kl-footer">&copy; 2027 SkinCare Lab. &middot; Group 6 &middot; Edukasi Dermatologi AI</div>',
        unsafe_allow_html=True,
    )
