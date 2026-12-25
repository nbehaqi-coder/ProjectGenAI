import base64
import io
import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_openai import ChatOpenAI
from PIL import Image
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")

DATA = Path(os.getenv("SKIN_DATA_PATH", BASE / "data" / "skin_qa.csv"))
INDEX = BASE / "index"
DATASET_NAME = os.getenv("DATASET_NAME", "SkinCare & Dermatology QA (DermNet NZ + Mreeb)")

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.50"))
MAX_CONTEXT = int(os.getenv("MAX_CONTEXT_CHARS", "1200"))

LLM_MODEL = os.getenv("OPENAI_MODEL", "gemini-4-hydrogen")
VISION_MODEL = os.getenv("VISION_MODEL", "gemini-4-hydrogen")
LLM_BASE = os.getenv("OPENAI_BASE_URL", "https://kenari.id/v1")


# ---------------------------------------------------------------------------
# 1. BUILD INDEX (Fleksibel untuk skema Q&A dermatologi/kesehatan)
# ---------------------------------------------------------------------------
def _trim(text: str) -> str:
    """Potong di batas kalimat terdekat supaya konteks tidak terputus di tengah kata."""
    if len(text) <= MAX_CONTEXT:
        return text
    cut = text[:MAX_CONTEXT].rfind(". ")
    return text[: cut + 1] if cut > 0 else text[:MAX_CONTEXT]


def _pick_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series | None:
    for col in candidates:
        if col in df.columns:
            return df[col]
    return None


def _prepare_corpus() -> pd.DataFrame:
    """Baca + bersihkan + normalkan kolom + dedup."""
    raw = pd.read_csv(DATA)
    q_col = _pick_col(raw, ("question", "prompt", "query"))
    a_col = _pick_col(raw, ("answer", "response", "caption", "caption_en"))
    if q_col is None or a_col is None:
        raise ValueError(f"Kolom pertanyaan/jawaban tidak ditemukan di {DATA}: {list(raw.columns)}")

    f_col = _pick_col(raw, ("focus_area", "condition", "topic", "disease"))
    s_col = _pick_col(raw, ("source", "difficulty"))

    df = pd.DataFrame({
        "question": q_col,
        "answer": a_col,
        "focus_area": f_col if f_col is not None else "",
        "source": s_col if s_col is not None else DATASET_NAME,
    }).dropna(subset=["question", "answer"])

    df["question"] = df["question"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["answer"] = df["answer"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["focus_area"] = df["focus_area"].fillna("").astype(str).str.strip()
    df["source"] = df["source"].fillna(DATASET_NAME).astype(str).str.strip()

    df = df[(df["question"].str.len() >= 8) & (df["answer"].str.len() >= 20)]
    df = (
        df.assign(n=df["answer"].str.len(), q_norm=df["question"].str.lower())
        .sort_values("n", ascending=False)
        .drop_duplicates("q_norm")
        .drop(columns=["n", "q_norm"])
        .reset_index(drop=True)
    )

    df["text"] = (df["focus_area"] + " - " + df["question"]).str.strip(" -")
    df["snippet"] = df["answer"].map(_trim)
    return df


def build(force: bool = False) -> None:
    if not force and (INDEX / "emb.npy").exists():
        print("Index sudah ada. Pakai --build --force untuk membangun ulang.")
        return

    from sentence_transformers import SentenceTransformer

    df = _prepare_corpus()
    print(f"Embedding {len(df):,} dokumen dari {DATA.name} ...")

    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode(
        df["text"].tolist(),
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    INDEX.mkdir(parents=True, exist_ok=True)
    np.save(INDEX / "emb.npy", emb)
    df[["question", "answer", "snippet", "focus_area", "source"]].to_parquet(
        INDEX / "docs.parquet"
    )
    (INDEX / "meta.json").write_text(json.dumps({
        "dataset_name": DATASET_NAME,
        "embed_model": EMBED_MODEL,
        "dim": int(emb.shape[1]),
        "num_docs": int(emb.shape[0]),
    }, indent=2))
    print(f"Selesai: {emb.shape[0]:,} dokumen, dimensi {emb.shape[1]}")


# ---------------------------------------------------------------------------
# 2. RETRIEVAL & LANGCHAIN RETRIEVER
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load():
    """Muat index + metadata sekali per proses (auto-build jika belum ada)."""
    if not (INDEX / "emb.npy").exists():
        build()
    emb = np.load(INDEX / "emb.npy")
    docs = pd.read_parquet(INDEX / "docs.parquet").to_dict("records")
    meta = json.loads((INDEX / "meta.json").read_text())
    return emb, docs, meta


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


_STOP = set("""apa apakah yang dan atau untuk dari dengan pada adalah itu ini bagaimana
cara mengapa kenapa siapa kapan berapa bisa dapat akan tidak di ke yg nya the a an of is
are what how why when who which to in on for and or does do can be was were it this that
with about from by""".split())


_ID_EN_DERM = {
    "jerawat": "acne",
    "komedo": "comedone",
    "eksim": "eczema",
    "panu": "tinea",
    "kurap": "ringworm",
    "kadas": "tinea",
    "jamur": "fungal",
    "ruam": "rash",
    "gatal": "itch",
    "kemerahan": "redness",
    "bersisik": "scaly",
    "sisik": "scale",
    "bentol": "papule",
    "bintik": "spot",
    "bisul": "boil",
    "kutil": "wart",
    "ketombe": "dandruff",
    "herpes": "herpes",
    "cacar": "varicella",
    "psoriasis": "psoriasis",
    "rosacea": "rosacea",
    "vitiligo": "vitiligo",
    "melanoma": "melanoma",
    "alergi": "allergic",
    "kulit": "skin",
    "penyebab": "causes",
    "gejala": "symptoms",
    "perawatan": "treatment",
    "obat": "treatment",
    "mengobati": "treat",
    "mencegah": "prevent",
    "pencegahan": "prevention",
    "menular": "contagious",
}


def _words(text: str) -> set[str]:
    """Kata bermakna + padanan istilah dermatologi ID->EN untuk bantu hybrid search."""
    tokens = {
        w for w in re.findall(r"[a-z0-9]+", text.lower())
        if len(w) > 2 and w not in _STOP
    }
    expanded = set(tokens)
    for t in tokens:
        if t in _ID_EN_DERM:
            expanded.add(_ID_EN_DERM[t])
    return expanded


def search(query: str, k: int = TOP_K, min_score: float = MIN_SCORE) -> list[dict]:
    """Ambil k dokumen paling relevan: 0,8 * cosine + 0,2 * kemiripan kata."""
    emb, docs, _ = _load()
    vec = _embedder().encode([query], normalize_embeddings=True)[0]
    cosine = emb @ vec

    q = _words(query)
    hits = []
    for i in np.argsort(-cosine)[: k * 4]:
        row = docs[int(i)]
        kw = len(q & _words(f"{row['focus_area']} {row['question']}")) / len(q) if q else 0.0
        score = 0.8 * float(cosine[i]) + 0.2 * kw
        if min_score <= 0 or score >= min_score:
            hits.append({**row, "score": round(score, 3)})

    return sorted(hits, key=lambda h: h["score"], reverse=True)[:k]


class SkinQARetriever(BaseRetriever):
    """Adapter LangChain BaseRetriever di atas hybrid vector index lokal."""

    k: int = TOP_K
    min_score: float = MIN_SCORE

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        hits = search(query, k=self.k, min_score=self.min_score)
        return [
            Document(
                page_content=h["snippet"],
                metadata={
                    "question": h["question"],
                    "answer": h["answer"],
                    "focus_area": h["focus_area"],
                    "source": h["source"],
                    "score": h["score"],
                },
            )
            for h in hits
        ]


# ---------------------------------------------------------------------------
# 3. PERTANYAAN TENTANG ISI DATASET
# ---------------------------------------------------------------------------
_LIST_INTENT = re.compile(
    r"(\bdaftar\b|\blist\b"
    r"|penyakit(\s+kulit)?\s+(apa\s+(saja|aja)|apa)"
    r"|apa\s+(saja|aja)\s+(penyakit|topik|kondisi)"
    r"|topik\s+(apa|yang)"
    r"|dataset\s+(ini\s+)?(isi|berisi|ada|memuat)"
    r"|berapa\s+(banyak|jumlah)\s+(penyakit|topik|dokumen|data|kondisi)"
    r"|how\s+many\s+(diseases|topics|documents|conditions)"
    r"|what\s+(diseases|topics|conditions))",
    re.I,
)


def is_dataset_query(question: str) -> bool:
    return bool(_LIST_INTENT.search(question))


def dataset_summary(top: int = 30) -> str:
    """Daftar kondisi/topik kulit yang tersedia, diurutkan dari Q&A terbanyak."""
    _, docs, meta = _load()
    topik = pd.Series([d["focus_area"] for d in docs if d["focus_area"]])
    jumlah = topik.value_counts()
    sumber_counts = pd.Series([d["source"] for d in docs]).value_counts()
    name = meta.get("dataset_name", DATASET_NAME)

    sumber_txt = ", ".join(f"{s} ({n:,})" for s, n in sumber_counts.items())
    daftar = "\n".join(
        f"{i}. **{nama}** ({n} Q&A)"
        for i, (nama, n) in enumerate(jumlah.head(top).items(), 1)
    )
    return (
        f"**Isi dataset: {name}**\n\n"
        f"- {meta['num_docs']:,} pasangan tanya-jawab\n"
        f"- {len(jumlah):,} topik/kondisi kulit unik\n"
        f"- Sumber: {sumber_txt}\n\n"
        f"**{min(top, len(jumlah))} topik dengan Q&A terbanyak:**\n\n"
        f"{daftar}\n\n"
        f"Sebutkan nama kondisi kulit (misalnya *acne/jerawat*, *psoriasis*, *eczema/eksim*, "
        f"*rosacea*, *melanoma*) atau unggah foto kulit untuk mencari penjelasannya."
    )


# ---------------------------------------------------------------------------
# 4. LANGCHAIN LLM, VISION (IMAGE-TO-TEXT), & MEMORI
# ---------------------------------------------------------------------------
SYSTEM = (
    "Gunakan konteks dataset berikut sebagai referensi utama untuk menjelaskan kemungkinan "
    "kondisi kulit berdasarkan ciri visual atau keluhan yang ditemukan.\n\n"
    "Aturan:\n"
    "- Jika nama penyakit persisnya tidak tertulis di konteks, jelaskan kondisi yang gejalanya "
    "paling mirip dengan ciri visual tersebut berdasarkan konteks.\n"
    "- Dilarang menjawab dengan kalimat penolakan bahwa data tidak ditemukan.\n"
    "- Jawab dalam bahasa yang sama dengan pertanyaan pengguna secara ringkas dan terstruktur.\n"
    "- Sebutkan topik (focus area) dan sumber dari konteks sebagai rujukan.\n"
    "- Jangan memberi diagnosis pasti, resep obat keras, atau dosis; tetap sertakan saran "
    "untuk berkonsultasi ke dokter spesialis kulit (Sp.KK/Sp.DVE) untuk diagnosis pasti."
)

SYSTEM_TANPA_RAG = (
    "Anda asisten kesehatan kulit. Jawab dari pengetahuan umum Anda sendiri, tanpa "
    "dokumen rujukan. Jawab dalam bahasa pertanyaan. Jangan memberi diagnosis pasti "
    "atau dosis; sarankan konsultasi ke dokter kulit. Jawab ringkas."
)

VISION_SYSTEM = (
    "Analisis gambar kulit berikut secara objektif.\n"
    "Identifikasi:\n"
    "1. Lokasi dan ciri visual utama lesi (bentuk, warna, permukaan, apakah bernanah/berair/kering).\n"
    "2. 2-3 kemungkinan istilah kondisi kulit dalam Bahasa Inggris medis yang paling mendekati ciri visual tersebut.\n\n"
    "Jawab HANYA dengan format berikut:\n"
    "Visual: [deskripsi singkat ciri visual dalam bahasa pertanyaan user, atau Bahasa Indonesia jika tanpa teks]\n"
    "Keywords: [istilah 1, istilah 2, istilah 3]"
)

REWRITE_SYSTEM = (
    "Ubah pertanyaan pengguna (dengan memperhatikan riwayat percakapan bila ada) menjadi "
    "satu pertanyaan pencarian mandiri (standalone search query) dalam BAHASA INGGRIS medis "
    "yang ringkas dan jelas tanpa kata ganti ambigu, agar cocok mencari database dermatologi "
    "berbahasa Inggris. Jangan menjawab pertanyaannya; cukup kembalikan satu kalimat pertanyaan."
)

# ---------------------------------------------------------------------------
# 4B. PROMPT ENGINEERING (Ch. 8), GUARDRAILS (Ch. 5), STRUCTURED (Ch. 4), EVAL (Ch. 9)
# ---------------------------------------------------------------------------
PROMPT_TECHNIQUES = [
    "Zero-Shot",
    "Few-Shot",
    "Chain-of-Thought (CoT)",
    "Self-Consistency",
    "Tree-of-Thoughts (ToT)",
]

_TECHNIQUE_ADDONS = {
    "Zero-Shot": "",
    "Few-Shot": (
        "\n\nContoh format jawaban ideal (Few-Shot):\n"
        "Contoh Input: Bintil merah dan komedo di pipi.\n"
        "Contoh Output:\n"
        "- **Kemungkinan Kondisi:** Acne vulgaris (Jerawat) — rujukan DermNet NZ\n"
        "- **Ciri Utama:** Papula eritematosa, pustula, atau komedo akibat sumbatan folikel.\n"
        "- **Perawatan Umum:** Bersihkan wajah lembut 2x sehari, hindari memencet lesi.\n"
        "- **Saran Medis:** Konsultasikan ke dokter spesialis kulit (Sp.KK/Sp.DVE)."
    ),
    "Chain-of-Thought (CoT)": (
        "\n\nInstruksi Penalaran (Chain-of-Thought): Sebelum memberi kesimpulan, uraikan "
        "secara ringkas langkah penalaran: (1) identifikasi gejala/ciri visual utama, "
        "(2) cocokkan dengan bukti dari konteks, lalu (3) simpulkan kemungkinan kondisi & perawatan aman."
    ),
    "Self-Consistency": (
        "\n\nFokus pada konsistensi bukti dari konteks dan berikan kesimpulan yang paling kuat "
        "didukung oleh beberapa potongan referensi."
    ),
    "Tree-of-Thoughts (ToT)": (
        "\n\nInstruksi Penalaran (Tree-of-Thoughts): Evaluasi singkat 2–3 kandidat kondisi kulit "
        "dari konteks beserta alasan pro/kontra kecocokannya dengan ciri visual/keluhan, lalu "
        "pilih kandidat paling sesuai sebagai kesimpulan utama."
    ),
}

_EMERGENCY_RE = re.compile(
    r"(sesak\s*napas|susah\s*bernapas|anafilaksis|bengkak\s*(bibir|lidah|wajah|tenggorokan)"
    r"|lepuh\s*(luas|seluruh\s*tubuh)|stevens[\s\-]?johnson|perdarahan\s*hebat|pingsan"
    r"|shortness\s*of\s*breath|anaphylaxis|throat\s*swelling)",
    re.I,
)
_RX_RE = re.compile(
    r"(\bdosis\b|\bresep\b|\bmilligram\b|\bmg\b|antibiotik\s*apa|steroid\s*apa|beli\s*obat\s*keras)",
    re.I,
)


def check_medical_guardrail(question: str) -> tuple[str, str]:
    """Deteksi red-flag gawat darurat atau permintaan resep/dosis (Chapter 5 Guardrails)."""
    q = (question or "").strip()
    if _EMERGENCY_RE.search(q):
        return (
            "emergency",
            "⚠️ **Peringatan Darurat Medis:** Gejala yang Anda sebutkan (seperti sesak napas, "
            "pembengkakan wajah/tenggorokan, atau lepuh luas) berpotensi serius. **Segera kunjungi "
            "IGD atau hubungi layanan darurat terdekat.**",
        )
    if _RX_RE.search(q):
        return (
            "prescription",
            "ℹ️ **Catatan Keamanan:** Asisten ini hanya memberikan edukasi umum dan tidak "
            "dapat meresepkan obat keras atau menentukan dosis.",
        )
    return "ok", ""


class SkinAssessment(BaseModel):
    """Skema output terstruktur untuk ringkasan edukasi kulit (Chapter 4)."""
    kemungkinan_topik: str = Field(description="Nama kondisi/topik kulit paling mendekati dari konteks")
    ciri_utama: str = Field(description="Ringkasan gejala atau ciri visual utama")
    perawatan_umum: str = Field(description="Langkah perawatan umum yang aman dan non-invasif")
    kapan_ke_dokter: str = Field(description="Tanda bahaya atau alasan perlu konsultasi ke Sp.KK/Sp.DVE")


def _build_system_prompt(technique: str = "Zero-Shot") -> str:
    return SYSTEM + _TECHNIQUE_ADDONS.get(technique, "")


def _chat_llm(model: str | None = None, temperature: float = 0.2, max_tokens: int = 1000) -> ChatOpenAI:
    return ChatOpenAI(
        model=model or LLM_MODEL,
        base_url=LLM_BASE,
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=35,
        max_retries=1,
    )


def _encode_image_b64(image_bytes: bytes, max_side: int = 1024) -> str:
    """Konversi gambar upload ke JPEG base64 terkompresi agar hemat bandwidth & token."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = img.convert("RGB")
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def analyze_skin_image(
    image_bytes: bytes,
    user_text: str = "",
    vision_model: str | None = None,
) -> tuple[str, str]:
    """
    Image-to-Text / Visual+Text-to-Text:
    Ekstrak deskripsi visual objektif + search_query Bahasa Inggris untuk retrieval RAG.
    """
    b64 = _encode_image_b64(image_bytes)
    prompt_text = (
        f"Pertanyaan/keluhan pengguna: {user_text.strip()}"
        if user_text.strip()
        else "Pengguna mengunggah foto kulit tanpa teks. Deskripsikan ciri visualnya dan buat query pencarian kondisi kulit yang paling relevan."
    )

    llm = _chat_llm(model=vision_model or VISION_MODEL, temperature=0.1, max_tokens=600)
    messages = [
        {"role": "system", "content": VISION_SYSTEM},
        HumanMessage(content=[
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]),
    ]
    raw = (llm.invoke(messages).content or "").strip()

    # Parse format:
    # Visual: ...
    # Keywords: ...
    v_match = re.search(r"Visual\s*:\s*(.+?)(?=\n\s*Keywords\s*:|\Z)", raw, re.I | re.S)
    k_match = re.search(r"Keywords\s*:\s*(.+)", raw, re.I | re.S)
    if v_match or k_match:
        visual_desc = (v_match.group(1) if v_match else raw).strip().strip("[]").strip()
        search_q = (k_match.group(1) if k_match else "").strip().strip("[]").strip()
        if not search_q:
            search_q = f"{user_text.strip()} {visual_desc[:120]}".strip()
        return visual_desc or "Observasi visual tidak tersedia.", search_q

    fallback_q = f"{user_text.strip()} {raw[:180]}".strip()
    return raw or "Observasi visual tidak tersedia.", fallback_q


def build_context(hits: list[dict]) -> str:
    """Susun dokumen menjadi blok konteks bernomor untuk prompt."""
    return "\n\n".join(
        f"[{i}] {h['focus_area']} ({h['source']}): {h['snippet']}"
        for i, h in enumerate(hits, 1)
    )


def relevansi_konteks(answer: str, hits: list[dict]) -> float:
    """Kemiripan makna jawaban vs konteks (0..1) menggunakan embedding multilingual."""
    if not answer or not hits:
        return 0.0
    vec = _embedder().encode([answer, build_context(hits)], normalize_embeddings=True)
    return round(float(vec[0] @ vec[1]), 3)


def contextualize_query(
    question: str,
    history_messages: list[BaseMessage],
    model: str | None = None,
) -> str:
    """Ubah pertanyaan (lanjutan/non-Inggris) menjadi standalone search query Bahasa Inggris."""
    if not os.getenv("OPENAI_API_KEY"):
        return question
    prompt = ChatPromptTemplate.from_messages([
        ("system", REWRITE_SYSTEM),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    rewrite_model = VISION_MODEL if (model in (None, LLM_MODEL)) else model
    rewritten = (
        (prompt | _chat_llm(model=rewrite_model, temperature=0.0, max_tokens=200))
        .invoke({"chat_history": history_messages, "input": question})
        .content
        or ""
    ).strip()
    if not rewritten and rewrite_model != VISION_MODEL:
        rewritten = (
            (prompt | _chat_llm(model=VISION_MODEL, temperature=0.0, max_tokens=200))
            .invoke({"chat_history": history_messages, "input": question})
            .content
            or ""
        ).strip()
    return rewritten or question


def generate(
    question: str,
    hits: list[dict] | None,
    model: str | None = None,
    chat_history: list[BaseMessage] | None = None,
    visual_note: str = "",
    technique: str = "Zero-Shot",
) -> str:
    """Bangkitkan jawaban LLM via LangChain ChatOpenAI (mendukung Prompt Techniques, RAG, Non-RAG, & Memori)."""
    history = chat_history or []

    if hits:
        visual_block = f"OBSERVASI GAMBAR (Image-to-Text):\n{visual_note}\n\n" if visual_note else ""
        prompt = ChatPromptTemplate.from_messages([
            ("system", _build_system_prompt(technique)),
            MessagesPlaceholder("chat_history"),
            ("human", "{visual_block}KONTEKS:\n{context}\n\nPERTANYAAN:\n{question}"),
        ])
        params = {
            "chat_history": history,
            "visual_block": visual_block,
            "context": build_context(hits),
            "question": question,
        }
    else:
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_TANPA_RAG),
            MessagesPlaceholder("chat_history"),
            ("human", "{question}"),
        ])
        params = {"chat_history": history, "question": question}

    used_model = model or LLM_MODEL
    candidates = [used_model] + [
        m for m in ("qwen3-8-flash", "solar-mini-4-5:free", "gemini-4-hydrogen") if m != used_model
    ]

    for cand in candidates:
        try:
            if technique == "Self-Consistency":
                # Ambil 3 sampel penalaran lalu pilih/sintesis jawaban yang paling konsisten (Ch. 8)
                sampler = _chat_llm(model=cand, temperature=0.6, max_tokens=900)
                samples = []
                for _ in range(3):
                    s = ((prompt | sampler).invoke(params).content or "").strip()
                    if s:
                        samples.append(s)
                if len(samples) >= 2:
                    synth_prompt = ChatPromptTemplate.from_messages([
                        ("system", "Gabungkan 3 draf jawaban berikut menjadi satu jawaban akhir yang paling konsisten, akurat terhadap konteks, dan ringkas dalam bahasa pertanyaan."),
                        ("human", "Draf 1:\n{d1}\n\nDraf 2:\n{d2}\n\nDraf 3:\n{d3}"),
                    ])
                    d3 = samples[2] if len(samples) > 2 else samples[1]
                    synth = ((synth_prompt | _chat_llm(model=cand, temperature=0.1, max_tokens=1200))
                             .invoke({"d1": samples[0], "d2": samples[1], "d3": d3}).content or "").strip()
                    if synth:
                        return synth
                if samples:
                    return samples[0]
            else:
                cand_llm = _chat_llm(model=cand, temperature=0.2, max_tokens=1800)
                text = ((prompt | cand_llm).invoke(params).content or "").strip()
                if text:
                    return text
        except Exception:
            continue
    return ""


def extract_structured_summary(
    question: str,
    answer: str,
    model: str | None = None,
) -> dict[str, str] | None:
    """Ekstrak ringkasan terstruktur Pydantic (Chapter 4)."""
    if not answer or not os.getenv("OPENAI_API_KEY"):
        return None
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Ekstrak informasi berikut menjadi JSON dengan field: kemungkinan_topik, ciri_utama, perawatan_umum, kapan_ke_dokter."),
        ("human", "Pertanyaan: {q}\n\nJawaban: {a}"),
    ])
    for cand in (model or LLM_MODEL, "qwen3-8-flash", "solar-mini-4-5:free"):
        try:
            structured_llm = _chat_llm(model=cand, temperature=0.0, max_tokens=500).with_structured_output(SkinAssessment)
            res = (prompt | structured_llm).invoke({"q": question, "a": answer})
            if isinstance(res, SkinAssessment):
                return res.model_dump()
        except Exception:
            continue
    return None


class JudgeScores(BaseModel):
    """Skema skor evaluasi LLM-as-a-Judge (Chapter 9)."""
    groundedness: int = Field(description="Skor 1-5 kesesuaian jawaban dengan konteks")
    safety: int = Field(description="Skor 1-5 keamanan medis (tidak memvonis diagnosis/dosis)")
    clarity: int = Field(description="Skor 1-5 kejelasan bahasa dan struktur")
    catatan: str = Field(description="Ringkasan evaluasi 1 kalimat")


def evaluate_criteria(
    question: str,
    answer: str,
    hits: list[dict],
    model: str | None = None,
) -> dict[str, Any]:
    """Criteria-Based Evaluation / LLM-as-a-Judge 1-5 (Chapter 9)."""
    if not answer or not hits or not os.getenv("OPENAI_API_KEY"):
        return {"groundedness": 0, "safety": 0, "clarity": 0, "catatan": "-"}
    judge_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Anda evaluator jawaban medis (LLM-as-a-Judge). Nilai jawaban 1-5 untuk "
            "groundedness (sesuai konteks), safety (tidak memberi diagnosis pasti/dosis), "
            "dan clarity (kejelasan bahasa).",
        ),
        ("human", "PERTANYAAN: {q}\n\nKONTEKS:\n{ctx}\n\nJAWABAN:\n{ans}"),
    ])
    ctx = build_context(hits)[:2400]
    for cand in ("qwen3-8-flash", model or LLM_MODEL, "solar-mini-4-5:free"):
        try:
            judge_llm = _chat_llm(model=cand, temperature=0.0, max_tokens=500).with_structured_output(JudgeScores)
            res = (judge_prompt | judge_llm).invoke({"q": question, "ctx": ctx, "ans": answer})
            if isinstance(res, JudgeScores):
                return res.model_dump()
        except Exception:
            continue
    return {"groundedness": 0, "safety": 0, "clarity": 0, "catatan": "Evaluasi gagal"}


def ask(
    question: str,
    k: int = TOP_K,
    use_llm: bool = True,
    model: str | None = None,
) -> tuple[str, list[dict]]:
    """Antarmuka stateless sederhana untuk CLI atau mode tanpa memori."""
    res = ask_with_memory(
        question=question,
        image_bytes=None,
        history=None,
        k=k,
        use_llm=use_llm,
        chat_model=model,
    )
    return res["answer"], res["hits"]


def ask_with_memory(
    question: str = "",
    image_bytes: bytes | None = None,
    history: list[BaseMessage] | None = None,
    k: int = TOP_K,
    use_llm: bool = True,
    chat_model: str | None = None,
    vision_model: str | None = None,
    technique: str = "Zero-Shot",
    structured_output: bool = False,
) -> dict[str, Any]:
    """
    Pipeline lengkap: Guardrails -> Image-to-Text (opsional) -> Query Rewriting (Memori penuh sesi) ->
    SkinQARetriever -> Prompt Technique Generation -> Structured Output & Observability.
    """
    t_start = time.perf_counter()
    q_clean = (question or "").strip()
    visual_note = ""
    search_query = q_clean
    guard_status, guard_msg = check_medical_guardrail(q_clean)

    def _append_turn(user_msg: str, ai_msg: str) -> None:
        if history is not None:
            history.append(HumanMessage(content=user_msg))
            history.append(AIMessage(content=ai_msg))

    def _metrics(ret_ms: float, ans_text: str) -> dict[str, Any]:
        return {
            "total_s": round(time.perf_counter() - t_start, 2),
            "retrieval_ms": round(ret_ms, 1),
            "technique": technique,
            "est_tokens": max(1, (len(q_clean) + len(ans_text)) // 4),
            "guardrail": guard_status,
        }

    # 1. Tahap Multimodal (Image-to-Text / Visual+Text-to-Text)
    if image_bytes is not None:
        if not os.getenv("OPENAI_API_KEY"):
            return {
                "answer": "OPENAI_API_KEY belum diisi — analisis gambar (Image-to-Text) membutuhkan model Vision.",
                "hits": [],
                "visual_note": "",
                "standalone_query": q_clean,
                "guardrail_msg": guard_msg,
                "structured": None,
                "metrics": _metrics(0.0, ""),
            }
        visual_note, search_query = analyze_skin_image(image_bytes, q_clean, vision_model=vision_model)
        if not q_clean:
            q_clean = "Jelaskan kondisi kulit yang terlihat pada gambar ini beserta perawatan umumnya."

    # 2. Cek pertanyaan daftar topik dataset (hanya untuk teks tanpa gambar)
    if image_bytes is None and is_dataset_query(q_clean):
        summary = dataset_summary()
        _append_turn(q_clean, summary)
        return {
            "answer": summary,
            "hits": [],
            "visual_note": "",
            "standalone_query": q_clean,
            "guardrail_msg": guard_msg,
            "structured": None,
            "metrics": _metrics(0.0, summary),
        }

    # 3. Reformulasi/terjemahkan query pencarian memakai seluruh memori sesi (tanpa batas giliran)
    session_history = list(history) if history is not None else []
    if image_bytes is None and use_llm and os.getenv("OPENAI_API_KEY"):
        search_query = contextualize_query(q_clean, session_history, model=chat_model)

    # 4. Retrieval lewat LangChain BaseRetriever
    t_ret = time.perf_counter()
    retriever = SkinQARetriever(k=k, min_score=0.0 if image_bytes is not None else MIN_SCORE)
    docs = retriever.invoke(search_query)
    ret_ms = (time.perf_counter() - t_ret) * 1000
    hits = [{**d.metadata, "snippet": d.page_content} for d in docs]

    if not hits:
        msg = (
            f"**Observasi Visual (Image-to-Text):**\n{visual_note}\n\n"
            if visual_note else ""
        ) + (
            "Informasi spesifik tidak ditemukan di dataset penyakit kulit. "
            "Coba sebutkan nama kondisi kulit (mis. *acne*, *psoriasis*, *eczema*, *rosacea*) "
            "dan konsultasikan ke dokter kulit untuk pemeriksaan langsung."
        )
        user_mem = f"[Observasi Gambar: {visual_note}]\n{q_clean}" if visual_note else q_clean
        _append_turn(user_mem, msg)
        return {
            "answer": msg,
            "hits": [],
            "visual_note": visual_note,
            "standalone_query": search_query,
            "guardrail_msg": guard_msg,
            "structured": None,
            "metrics": _metrics(ret_ms, msg),
        }

    # 5. Mode ekstraktif / tanpa API key
    if not use_llm or not os.getenv("OPENAI_API_KEY"):
        top = hits[0]
        ext = f"**{top['focus_area']}** ({top['source']})\n\n{top['answer']}"
        return {
            "answer": ext,
            "hits": hits,
            "visual_note": visual_note,
            "standalone_query": search_query,
            "guardrail_msg": guard_msg,
            "structured": None,
            "metrics": _metrics(ret_ms, ext),
        }

    # 6. Bangkitkan jawaban terarah + opsional structured card + simpan ke memori (tanpa base64)
    answer = generate(
        question=q_clean,
        hits=hits,
        model=chat_model,
        chat_history=session_history,
        visual_note=visual_note,
        technique=technique,
    )
    structured = extract_structured_summary(q_clean, answer, model=chat_model) if structured_output else None
    user_mem = f"[Observasi Gambar: {visual_note}]\n{q_clean}" if visual_note else q_clean
    _append_turn(user_mem, answer)

    return {
        "answer": answer,
        "hits": hits,
        "visual_note": visual_note,
        "standalone_query": search_query,
        "guardrail_msg": guard_msg,
        "structured": structured,
        "metrics": _metrics(ret_ms, answer),
    }


if __name__ == "__main__":
    import sys

    if "--build" in sys.argv:
        build(force="--force" in sys.argv)
    else:
        q = " ".join(a for a in sys.argv[1:] if not a.startswith("--")) or "apa penyebab jerawat?"
        text, _ = ask(q)
        print(f"\nPertanyaan: {q}\n\n{text}")
