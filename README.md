# SkinCare Lab — Multimodal Dermatology RAG Assistant

Asisten tanya-jawab edukatif seputar **penyakit kulit & dermatologi** berbasis **LangChain (LCEL)** yang mendukung input teks maupun gambar (*Image-to-Text*), memori percakapan sesi penuh, serta teknik *prompting* dan evaluasi LLM.

## Web Deploy
https://projectgenai-group6.streamlit.app/

## Fitur Utama

- **Multimodal Input (`Chat`):** Mendukung **Text-to-Text**, **Image-to-Text** (foto kulit saja), dan **Visual + Text-to-Text** (foto kulit + pertanyaan). VLM mengekstrak deskripsi visual terstruktur (`Visual:` & `Keywords:`) sebelum pencarian RAG.
- **Full-Session LangChain Memory:** Menyimpan seluruh riwayat percakapan selama satu sesi aktif tanpa batas giliran (*turn*) dan mereformulasi pertanyaan lanjutan secara otomatis (`contextualize_query`).
- **Hybrid RAG Index (`SkinQARetriever`):** Dibangun dari gabungan `kingabzpro/dermatology-qa-firecrawl-dataset` (DermNet NZ) dan `Mreeb/Dermatology-Question-Answer-Dataset-For-Fine-Tuning` (`2.451` Q&A bersih, `530` topik kulit unik), dengan dukungan opsional `joshuachou/SkinCAP`.
- **Prompt Engineering:** Pilihan teknik di menu **Setelan** dan CLI `compare.py`:
  - `Zero-Shot`
  - `Few-Shot`
  - `Chain-of-Thought (CoT)`
  - `Self-Consistency` (3 jalur penalaran + sintesis)
  - `Tree-of-Thoughts (ToT)`
- **Structured Output & Medical Guardrails:**
  - `check_medical_guardrail()` mendeteksi gejala gawat darurat (*red flags*) dan permintaan resep/dosis obat keras.
  - Toggle **Output Terstruktur** (`SkinAssessment` via `with_structured_output`) menampilkan kartu ringkasan: *Topik*, *Ciri Utama*, *Perawatan Umum*, dan *Kapan ke Dokter*.
- **Evaluasi LLM-as-a-Judge & Observability:**
  - Tab **Perbandingan** memiliki kolom chat tersendiri untuk benchmark *stateless* **RAG vs tanpa RAG**.
  - Toggle **Evaluasi LLM-as-a-Judge** (`JudgeScores`) menilai skor `1–5` untuk `groundedness`, `safety`, dan `clarity`.
  - Setiap respons Chat menampilkan teknik prompt yang digunakan, total latensi (`s`), dan estimasi token.

## Struktur Proyek

```text
Project3_SkinRAG/
├─ app.py                  # UI Streamlit (Chat Multimodal, Perbandingan, Dataset, Tentang, Setelan)
├─ rag.py                  # Core LangChain: retriever, VLM, memori, prompt, guardrails, judge
├─ compare.py              # CLI benchmark model (--prompt, --judge, --out)
├─ prepare_skin_dataset.py # Unduh & gabungkan dataset dermatologi ke data/skin_qa.csv
├─ data/                   # skin_qa.csv
└─ index/                  # emb.npy, docs.parquet, meta.json
```

## Menyiapkan Dataset & Index

```bash
pip install -r requirements.txt
python prepare_skin_dataset.py    # unduh & bersihkan data/skin_qa.csv
python rag.py --build --force     # bangun index/emb.npy + docs.parquet
```

> Untuk ikut menggabungkan `joshuachou/SkinCAP` (gated di Hugging Face), setujui akses di halaman dataset Hugging Face lalu isi `HF_TOKEN` di `.env` (atau simpan `skincap_v240623.csv` ke `data/`).

## Menjalankan Aplikasi & Benchmark

```bash
streamlit run app.py
```

Contoh benchmark CLI dengan teknik prompt & *LLM-as-a-Judge*:

```bash
python compare.py --prompt "Chain-of-Thought (CoT)" --judge
```

## Catatan

- Informasi bersifat edukatif, bukan pengganti pemeriksaan atau diagnosis dokter spesialis kulit (`Sp.KK`/`Sp.DVE`).
