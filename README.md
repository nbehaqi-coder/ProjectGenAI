# SkinCare Multimodal RAG Assistant (LangChain + Memory + Image-to-Text)

Asisten tanya-jawab edukatif seputar **penyakit kulit & dermatologi** dengan:
- **Multimodal Input:** Text-to-Text, Image-to-Text (foto kulit saja), dan Visual + Text-to-Text (foto kulit + pertanyaan).
- **LangChain Conversational Memory (`InMemoryChatMessageHistory` + `trim_messages`):** Mendukung pertanyaan lanjutan (*follow-up*) dengan *query rewriting* otomatis sebelum retrieval.
- **Hybrid RAG Index (`SkinQARetriever`):** Dibangun dari gabungan `kingabzpro/dermatology-qa-firecrawl-dataset` (DermNet NZ) dan `Mreeb/Dermatology-Question-Answer-Dataset-For-Fine-Tuning` (`2.451` Q&A bersih), serta mendukung penambahan opsional `joshuachou/SkinCAP`.

## Menyiapkan Dataset & Index

```bash
pip install -r requirements.txt
python prepare_skin_dataset.py   # unduh & bersihkan data/skin_qa.csv
python rag.py --build --force    # bangun index/emb.npy + docs.parquet
```

> Untuk ikut menggabungkan `joshuachou/SkinCAP` (gated di Hugging Face), setujui akses di halaman dataset Hugging Face lalu isi `HF_TOKEN` di `.env` (atau simpan `skincap_v240623.csv` ke `data/`), lalu jalankan ulang kedua perintah di atas.

## Menjalankan Aplikasi

```bash
streamlit run app.py
```

## Web Deploy
https://projectgenai-group6.streamlit.app/

## Catatan

- Informasi bersifat edukatif, bukan pengganti pemeriksaan atau diagnosis dokter spesialis kulit.
