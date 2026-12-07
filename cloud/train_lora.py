"""QLoRA fine-tuning of STAIR (or DSI) on a free NVIDIA GPU (Kaggle / Colab).

Builds every example with the model's chat template and computes the loss on
the answer only (same as mlx-lm --mask-prompt), so `stair.evaluate --backend hf`
scores it exactly as it was trained. Checkpoints are saved each epoch for the
dev-set sweep (the paper's early stopping on dev Recall@1).

  python cloud/train_lora.py --base Qwen/Qwen2.5-3B-Instruct \
      --data data/pharm/stair --out runs/stair --epochs 2
"""
import argparse
import json
import math
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU per process

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer,  # noqa: E402
                          BitsAndBytesConfig, Trainer, TrainingArguments)


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def chat_ids(tok, messages, **kw):
    ids = tok.apply_chat_template(messages, tokenize=True, **kw)
    return list(ids["input_ids"] if isinstance(ids, dict) else ids)


def encode(rows, tok):
    items = []
    for r in rows:
        user = [{"role": "user", "content": r["prompt"]}]
        p = chat_ids(tok, user, add_generation_prompt=True)
        full = chat_ids(tok, user + [{"role": "assistant", "content": r["completion"]}])
        assert full[:len(p)] == p, "chat template mismatch; pick another base model"
        items.append((full, [-100] * len(p) + full[len(p):]))
    return items


def collate(batch, pad_id):
    n = max(len(x) for x, _ in batch)
    return {
        "input_ids": torch.tensor([x + [pad_id] * (n - len(x)) for x, _ in batch]),
        "labels": torch.tensor([y + [-100] * (n - len(y)) for _, y in batch]),
        "attention_mask": torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in batch]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data", required=True, help="dir with train.jsonl (stair/ or dsi/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base)
    tok.pad_token = tok.pad_token or tok.unk_token or tok.eos_token
    train = encode(read(os.path.join(args.data, "train.jsonl")), tok)
    lengths = sorted(len(x) for x, _ in train)
    print(f"{len(train)} examples | tokens per example: median {lengths[len(lengths)//2]}, "
          f"max {lengths[-1]} | ~{sum(lengths) / 1e6:.2f}M tokens per epoch", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.base, device_map={"": 0}, torch_dtype=torch.float16,
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(  # paper: r=16, alpha=32
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train) / (args.batch * args.grad_accum))
    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type="cosine", warmup_ratio=0.03, fp16=True, max_grad_norm=1.0,
        logging_steps=max(1, steps_per_epoch // 10), save_strategy="epoch",
        save_total_limit=4, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, report_to="none", dataloader_num_workers=0)
    Trainer(model=model, args=targs, train_dataset=train,
            data_collator=lambda b: collate(b, tok.pad_token_id)).train()
    model.save_pretrained(os.path.join(args.out, "adapter"))
    print("saved adapter ->", os.path.join(args.out, "adapter"))


if __name__ == "__main__":
    main()
