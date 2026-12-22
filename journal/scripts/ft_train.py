"""J1 + J2: (Q)LoRA fine-tune of the Tier B LLM on SLURP train (transcript -> plan JSON), resumable.

    python scripts/ft_train.py --model "D:/voice rag/models/Qwen2.5-7B-Instruct" --name qwen2.5-7b-ft
    python scripts/ft_train.py ... --max-minutes 90        # stop cleanly (checkpoint saved) after 90 min
    python scripts/ft_train.py --model ".../Qwen2.5-0.5B-Instruct" --name cpu-test --cpu-test    # laptop smoke test

Data: data/ft/slurp_train.jsonl (scripts/ft_data.py); eval loss on a fixed 400-example dev subset (seed 42) decides
early stopping and the best checkpoint (dev only; test is never used). Loss is on the answer tokens only.
GPU: 4-bit NF4 base + LoRA (r 16, alpha 32, all attention/MLP projections), bf16 if supported else fp16.
Resume: run the same command again; it continues from the last checkpoint in models_ft/<name>/.
Output: models_ft/<name>/adapter (LoRA weights + tokenizer) and results/ft_<name>.json (settings, losses, time).
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def compat_kwargs(cls, **kw):
    """transformers changed names between 4.x and 5.x (warmup_ratio -> fractional warmup_steps): keep what exists."""
    import inspect
    params = inspect.signature(cls.__init__).parameters
    if "warmup_ratio" in kw and "warmup_ratio" not in params:
        kw["warmup_steps"] = kw.pop("warmup_ratio")       # 5.x: a float < 1 is a fraction of the steps
    return {k: v for k, v in kw.items() if k in params or k == "output_dir"}


def dtype_kw(dtype):
    import transformers
    return {"dtype": dtype} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": dtype}


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def as_ids(x):
    return x["input_ids"] if isinstance(x, dict) or hasattr(x, "keys") else x


def encode(tok, ex, max_len):
    """input_ids for system+user+assistant; labels = -100 on the prompt, so only the answer is learned."""
    msgs = ex["messages"]
    prompt = list(as_ids(tok.apply_chat_template(msgs[:2], add_generation_prompt=True, tokenize=True)))
    full = list(as_ids(tok.apply_chat_template(msgs, tokenize=True)))
    if full[:len(prompt)] != prompt:
        raise ValueError("chat template: prompt is not a prefix of the full conversation")
    full = full[:max_len]
    labels = [-100] * min(len(prompt), len(full)) + full[len(prompt):]
    return {"input_ids": full, "labels": labels}


class Rows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(pad_id):
    def f(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for k, b in enumerate(batch):
            m = len(b["input_ids"])
            ids[k, :m], lab[k, :m], att[k, :m] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--eval-n", type=int, default=400)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop cleanly after this long (0 = no limit)")
    ap.add_argument("--no-4bit", action="store_true", help="GPU: load the base in bf16/fp16 instead of 4-bit")
    ap.add_argument("--cpu-test", action="store_true", help="tiny CPU smoke test (5 steps, small batches)")
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)
    set_seed(SEED)
    cuda = torch.cuda.is_available() and not a.cpu_test
    if a.cpu_test:
        a.max_steps, a.batch, a.grad_accum, a.eval_n, a.eval_steps = 5, 2, 1, 8, 5
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_rows = load_jsonl(ROOT / "data" / "ft" / "slurp_train.jsonl")
    dev_rows = load_jsonl(ROOT / "data" / "ft" / "slurp_dev.jsonl")
    dev_rows = random.Random(SEED).sample(dev_rows, min(a.eval_n, len(dev_rows)))
    if a.cpu_test:
        train_rows = train_rows[:64]
    train = Rows([encode(tok, r, a.max_len) for r in train_rows])
    dev = Rows([encode(tok, r, a.max_len) for r in dev_rows])
    print(f"train {len(train)} examples, dev-eval {len(dev)}; longest {max(len(r['input_ids']) for r in train.rows)} tokens",
          flush=True)

    bf16 = cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if cuda else torch.float32)
    kw = dtype_kw(dtype)
    if cuda and not a.no_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    if cuda:
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if cuda and not a.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif cuda:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    out = ROOT / "models_ft" / a.name
    t_start = time.time()

    class TimeBudget(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if a.max_minutes and time.time() - t_start > a.max_minutes * 60:
                control.should_save = True
                control.should_training_stop = True
            return control

    args = TrainingArguments(**compat_kwargs(
        TrainingArguments, output_dir=str(out), per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, max_steps=a.max_steps,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=10 if not a.cpu_test else 1,
        eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps", save_steps=a.eval_steps,
        save_total_limit=3, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        bf16=bf16, fp16=cuda and not bf16, gradient_checkpointing=cuda, report_to="none", seed=SEED,
        dataloader_num_workers=0, remove_unused_columns=False, use_cpu=not cuda))
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=dev, data_collator=collate(tok.pad_token_id),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=3), TimeBudget()])
    resume = any(out.glob("checkpoint-*"))
    print(f"{'resuming from the last checkpoint' if resume else 'starting'} -> {out}", flush=True)
    res = trainer.train(resume_from_checkpoint=resume or None)
    ev = trainer.evaluate()
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    info = {"name": a.name, "base_model": a.model, "cuda": cuda, "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "four_bit": cuda and not a.no_4bit, "dtype": str(dtype), "settings": {k: v for k, v in vars(a).items()},
            "n_train": len(train), "n_dev_eval": len(dev), "global_step": trainer.state.global_step,
            "epochs_done": round(trainer.state.epoch or 0, 3), "train_loss": res.training_loss,
            "best_eval_loss": trainer.state.best_metric, "final_eval_loss": ev.get("eval_loss"),
            "stopped_by_time_budget": bool(a.max_minutes and time.time() - t_start > a.max_minutes * 60),
            "minutes": round((time.time() - t_start) / 60, 1),
            "log_history": trainer.state.log_history}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"ft_{a.name}.json").write_text(json.dumps(info, indent=1, default=str))
    print(f"done: {info['global_step']} steps, {info['epochs_done']} epochs, best dev loss {info['best_eval_loss']}, "
          f"{info['minutes']} min -> {out / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
