"""
train_lora.py - Skrip Fine-Tuning LoRA / PEFT (Chapter 8: Conditioning LLMs).

CATATAN RINGAN LAPTOP:
Skrip ini TIDAK dijalankan oleh aplikasi Streamlit dan dependensinya (peft, trl,
transformers, bitsandbytes) TIDAK perlu diinstal di laptop Anda. Jalankan skrip ini
di Google Colab (GPU T4 gratis) atau server GPU:

    pip install transformers datasets peft trl accelerate bitsandbytes
    python train_lora.py --base_model Qwen/Qwen2.5-1.5B-Instruct --epochs 2
"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA Fine-Tuning untuk Dermatology QA.")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train_file", default="data/finetune_train.jsonl")
    parser.add_argument("--out_dir", default="lora_skin_adapter")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    # Lazy import agar laptop lokal tidak terbebani library GPU jika hanya membuka repo
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    train_path = Path(args.train_file)
    if not train_path.exists():
        raise FileNotFoundError(f"{train_path} tidak ditemukan. Jalankan prepare_finetune_data.py dulu.")

    ds = load_dataset("json", data_files={"train": str(train_path)})["train"]

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb,
        device_map="auto",
    )

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    sft_cfg = SFTConfig(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=25,
        save_strategy="epoch",
        max_seq_length=512,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )
    trainer.train()
    trainer.save_model(args.out_dir)
    print(f"Adapter LoRA tersimpan di {args.out_dir}")


if __name__ == "__main__":
    main()
