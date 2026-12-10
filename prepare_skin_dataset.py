"""
prepare_skin_dataset.py - Siapkan korpus Q&A penyakit kulit terstandar.

Sumber bawaan (publik, tanpa token):
1. kingabzpro/dermatology-qa-firecrawl-dataset (DermNet NZ Q&A + condition)
2. Mreeb/Dermatology-Question-Answer-Dataset-For-Fine-Tuning (Q&A dermatologi)

Sumber opsional (butuh persetujuan lisensi di HF + HF_TOKEN atau file lokal):
3. joshuachou/SkinCAP -> data/skincap_v240623.csv

Output:
    data/skin_qa.csv dengan kolom: question, answer, focus_area, source
"""

import os
import re
import urllib.request
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
OUT_CSV = DATA_DIR / "skin_qa.csv"

load_dotenv(BASE / ".env")

KINGABZPRO_URL = (
    "https://huggingface.co/datasets/kingabzpro/dermatology-qa-firecrawl-dataset"
    "/resolve/main/data/train-00000-of-00001.parquet"
)
MREEB_URL = (
    "https://huggingface.co/datasets/Mreeb/Dermatology-Question-Answer-Dataset-For-Fine-Tuning"
    "/resolve/main/combined_data.csv"
)
SKINCAP_CSV_URL = (
    "https://huggingface.co/datasets/joshuachou/SkinCAP/resolve/main/skincap_v240623.csv"
)


def _clean_text(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


def load_kingabzpro() -> pd.DataFrame:
    print("Mengunduh kingabzpro/dermatology-qa-firecrawl-dataset ...")
    df = pd.read_parquet(KINGABZPRO_URL)
    out = pd.DataFrame({
        "question": _clean_text(df["question"]),
        "answer": _clean_text(df["answer"]),
        "focus_area": _clean_text(df["condition"]),
        "source": "DermNet NZ (kingabzpro)",
    })
    print(f"  -> {len(out):,} baris, {out['focus_area'].nunique()} kondisi unik")
    return out


def _infer_topic(question: str) -> str:
    """Ekstrak topik singkat dari pertanyaan umum jika belum ada kolom condition."""
    m = re.search(
        r"(?:what is|what are|causes of|symptoms of|treat(?:ment)?(?: for| of)?|manage)\s+([a-z0-9\-\s]{3,40}?)(?:\?|$|\sand\s|\sin\s)",
        question,
        re.I,
    )
    return m.group(1).strip().title() if m else "Dermatology"


def load_mreeb() -> pd.DataFrame:
    print("Mengunduh Mreeb/Dermatology-Question-Answer-Dataset-For-Fine-Tuning ...")
    df = pd.read_csv(MREEB_URL)
    q = _clean_text(df["prompt"])
    out = pd.DataFrame({
        "question": q,
        "answer": _clean_text(df["response"]),
        "focus_area": q.map(_infer_topic),
        "source": "Dermatology-QA (Mreeb)",
    })
    print(f"  -> {len(out):,} baris")
    return out


def load_skincap_optional() -> pd.DataFrame | None:
    local_csv = DATA_DIR / "skincap_v240623.csv"
    hf_token = os.getenv("HF_TOKEN", "").strip()

    if not local_csv.exists() and hf_token:
        print("HF_TOKEN terdeteksi — mencoba mengunduh skincap_v240623.csv dari joshuachou/SkinCAP ...")
        req = urllib.request.Request(
            SKINCAP_CSV_URL,
            headers={"Authorization": f"Bearer {hf_token}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                local_csv.write_bytes(resp.read())
        except Exception as exc:
            print(f"  [Lewati SkinCAP] Gagal unduh ({exc}). Pastikan sudah Agree akses di Hugging Face.")
            return None

    if not local_csv.exists():
        print(
            "Info: joshuachou/SkinCAP dilewati (gated). Untuk menambahkannya nanti, "
            "setujui lisensi di Hugging Face lalu isi HF_TOKEN di .env atau letakkan "
            "skincap_v240623.csv di folder data/."
        )
        return None

    df = pd.read_csv(local_csv)
    disease_col = next((c for c in ("disease", "condition", "label") if c in df.columns), None)
    cap_col = next((c for c in ("caption_en", "caption", "description") if c in df.columns), None)
    if not cap_col:
        print(f"  [Lewati SkinCAP] Kolom caption tidak dikenali: {list(df.columns)}")
        return None

    disease = _clean_text(df[disease_col]) if disease_col else pd.Series(["Skin Lesion"] * len(df))
    caption = _clean_text(df[cap_col])
    out = pd.DataFrame({
        "question": "What are the clinical visual features of " + disease + "?",
        "answer": caption,
        "focus_area": disease,
        "source": "SkinCAP",
    })
    out = out[out["answer"].str.len() >= 20]
    print(f"  -> SkinCAP dimuat: {len(out):,} baris")
    return out


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    parts = [load_kingabzpro(), load_mreeb()]
    skincap = load_skincap_optional()
    if skincap is not None:
        parts.append(skincap)

    merged = pd.concat(parts, ignore_index=True)
    raw_n = len(merged)
    merged = merged[(merged["question"].str.len() >= 8) & (merged["answer"].str.len() >= 20)]
    merged = (
        merged.assign(n=merged["answer"].str.len(), q_norm=merged["question"].str.lower())
        .sort_values("n", ascending=False)
        .drop_duplicates("q_norm")
        .drop(columns=["n", "q_norm"])
        .reset_index(drop=True)
    )
    merged.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSelesai: {raw_n:,} mentah -> {len(merged):,} Q&A bersih tersimpan di {OUT_CSV}")
    print("Distribusi sumber:\n", merged["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
