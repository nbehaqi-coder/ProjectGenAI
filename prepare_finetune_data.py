"""
prepare_finetune_data.py - Ekspor data/skin_qa.csv ke format JSONL Fine-Tuning (Chapter 8).

Menghasilkan:
- data/finetune_train.jsonl (90%)
- data/finetune_val.jsonl   (10%)

Format kompatibel dengan OpenAI Fine-Tuning API maupun Hugging Face SFTTrainer (LoRA).
Ringan: hanya memakai pandas + json standar, berjalan < 1 detik di CPU.
"""

import json
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_CSV = BASE / "data" / "skin_qa.csv"
TRAIN_OUT = BASE / "data" / "finetune_train.jsonl"
VAL_OUT = BASE / "data" / "finetune_val.jsonl"

FINETUNE_SYSTEM = (
    "You are an educational dermatology assistant. Answer concisely and accurately "
    "based on verified dermatology knowledge. Do not give a definitive diagnosis or "
    "prescription dosage; advise consulting a dermatologist."
)


def main(val_ratio: float = 0.1, seed: int = 42) -> None:
    df = pd.read_csv(DATA_CSV).dropna(subset=["question", "answer"])
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    val_n = max(1, int(len(df) * val_ratio))
    val_df = df.iloc[:val_n]
    train_df = df.iloc[val_n:]

    def _write_jsonl(sub: pd.DataFrame, out_path: Path) -> None:
        with out_path.open("w", encoding="utf-8") as f:
            for row in sub.itertuples(index=False):
                rec = {
                    "messages": [
                        {"role": "system", "content": FINETUNE_SYSTEM},
                        {"role": "user", "content": str(row.question).strip()},
                        {"role": "assistant", "content": str(row.answer).strip()},
                    ]
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _write_jsonl(train_df, TRAIN_OUT)
    _write_jsonl(val_df, VAL_OUT)
    print(f"Selesai: {len(train_df):,} train -> {TRAIN_OUT.name}, {len(val_df):,} val -> {VAL_OUT.name}")


if __name__ == "__main__":
    main()
