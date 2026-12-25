"""
compare.py - bandingkan beberapa model LLM dengan konteks retrieval yang SAMA.
"""

import argparse
import csv
import sys
import time
import rag

DEFAULT_MODELS = ["deepseek-v4-1-flash", "glm-5-3-flash", "solar-mini-4-5:free"]

DEFAULT_QUESTIONS = [
    "apa penyebab jerawat dan bagaimana perawatannya?",
    "How is psoriasis treated?",
    "gejala eksim atopik",
]

relevansi_konteks = rag.relevansi_konteks


def run(models: list[str], questions: list[str], out_path: str | None, technique: str = "Zero-Shot", use_judge: bool = False) -> None:
    rows = []
    rag.search("warmup")

    for q in questions:
        t0 = time.perf_counter()
        hits = rag.search(q)
        retrieve_ms = (time.perf_counter() - t0) * 1000

        print("=" * 82)
        print(f"PERTANYAAN : {q} | PROMPT: {technique}")
        print(f"RETRIEVAL  : {len(hits)} dokumen ({retrieve_ms:.0f} ms) - sama untuk semua model")
        for h in hits[:3]:
            print(f"             [{h['score']:.3f}] {h['focus_area']}")
        print("-" * 82)

        if not hits:
            print("Tidak ada konteks di atas threshold - LLM tidak dipanggil.\n")
            continue

        for model in models:
            t1 = time.perf_counter()
            try:
                answer = rag.generate(q, hits, model=model, technique=technique)
                status = "ok" if answer else "kosong"
            except Exception as exc:
                answer, status = f"[ERROR] {type(exc).__name__}: {exc}", "error"
            elapsed = time.perf_counter() - t1

            row = {
                "pertanyaan": q,
                "model": model,
                "prompt": technique,
                "status": status,
                "latency_s": round(elapsed, 2),
                "chars": len(answer),
                "relevansi_konteks": relevansi_konteks(answer, hits) if status == "ok" else 0.0,
                "jawaban": answer,
            }
            if use_judge and status == "ok":
                j = rag.evaluate_criteria(q, answer, hits)
                row.update({"ground": j["groundedness"], "safety": j["safety"], "clarity": j["clarity"]})
            rows.append(row)

            print(f"{model:24} {elapsed:5.1f}s  {len(answer):4} char  "
                  f"relevansi={rows[-1]['relevansi_konteks']:.2f}  [{status}]")

        print()

    print("=" * 82)
    print(f"{'model':24} {'detik':>8} {'char':>8} {'relevansi':>11} {'gagal':>7}")
    for model in models:
        semua = [r for r in rows if r["model"] == model]
        ok = [r for r in semua if r["status"] == "ok"]
        gagal = len(semua) - len(ok)
        if not ok:
            print(f"{model:24} {'-':>8} {'-':>8} {'-':>11} {gagal:>7}")
            continue
        print(f"{model:24} {sum(r['latency_s'] for r in ok) / len(ok):8.1f} "
              f"{sum(r['chars'] for r in ok) / len(ok):8.0f} "
              f"{sum(r['relevansi_konteks'] for r in ok) / len(ok):11.2f} {gagal:>7}")

    if out_path and rows:
        with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nHasil lengkap: {out_path} ({len(rows)} baris)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bandingkan LLM pada konteks RAG yang sama.")
    parser.add_argument("pertanyaan", nargs="*", help="Pertanyaan (default: 3 contoh).")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help="Daftar model dipisah koma.")
    parser.add_argument("--out", default=None,
                        help="Simpan CSV (opsional). Default: tidak menulis file.")
    parser.add_argument("--prompt", default="Zero-Shot", choices=rag.PROMPT_TECHNIQUES,
                        help="Teknik prompt Ch. 8.")
    parser.add_argument("--judge", action="store_true",
                        help="Aktifkan evaluasi kriteria LLM-as-a-Judge (Ch. 9).")
    args = parser.parse_args()

    if not rag.os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY tidak ditemukan di .env - perbandingan butuh LLM.")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    questions = args.pertanyaan or DEFAULT_QUESTIONS

    print(f"Endpoint : {rag.LLM_BASE}")
    print(f"Model    : {', '.join(models)}")
    print(f"Setelan  : top-k {rag.TOP_K} | MIN_SCORE {rag.MIN_SCORE} | prompt {args.prompt}\n")

    run(models, questions, args.out, technique=args.prompt, use_judge=args.judge)


if __name__ == "__main__":
    main()
