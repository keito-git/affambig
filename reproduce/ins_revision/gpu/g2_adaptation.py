"""
g2_adaptation.py  (INS-D-26-9341 revision; R1 comment 5 - control task adaptation)

2x2 design on GoEmotions TEST (N=1,546): architecture {encoder, LLM} x adaptation {zero-shot, fine-tuned}.

  encoder / zero-shot  : roberta-large-mnli, NLI entailment over 28 hypotheses, softmax over labels
  encoder / fine-tuned : roberta-base fine-tuned here on the GoEmotions train split (soft labels)
  LLM / zero-shot      : Qwen2.5-7B-Instruct, full-label sequence scoring (g1_qwen_scoring.py)
  LLM / fine-tuned     : Qwen2.5-7B-Instruct + LoRA sequence-classification head, same recipe

Both fine-tuned models use the same recipe: soft-label cross-entropy against the normalised
annotation distribution of the train split, model selection (epoch) on the validation split
only, then a single evaluation on the test split.

Usage: python g2_adaptation.py {nli|roberta|qwen} [seed] [--smoke]
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

ROOT = Path("/root/ins_aura_rev1")
OUT = ROOT / "out"
LABELS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring",
          "confusion", "curiosity", "desire", "disappointment", "disapproval",
          "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
          "joy", "love", "nervousness", "optimism", "pride", "realization",
          "relief", "remorse", "sadness", "surprise", "neutral"]
SMOKE = "--smoke" in sys.argv


def load(split):
    if split == "test":
        df = pd.read_parquet(ROOT / "in/goemotions_test1546.parquet")
        c = np.stack(df["counts"].values).astype(float)
        y = c / c.sum(1, keepdims=True)
    else:
        df = pd.read_parquet(ROOT / f"in/goemotions_{split}_soft.parquet")
        y = np.stack(df["soft_label"].values).astype(float)
        keep = y.sum(1) > 0
        df, y = df[keep].reset_index(drop=True), y[keep]
        y = y / y.sum(1, keepdims=True)
    if SMOKE:
        df, y = df.head(64), y[:64]
    return df["id"].tolist(), df["text"].tolist(), y


def run_nli():
    t0 = time.time()
    name = "FacebookAI/roberta-large-mnli"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).cuda().eval()
    ent = model.config.label2id.get("ENTAILMENT", 2)
    ids, texts, _ = load("test")
    probs = np.zeros((len(texts), 28))
    with torch.no_grad():
        for i, t in enumerate(texts):
            hyp = [f"This text expresses {l}." for l in LABELS]
            enc = tok([t] * 28, hyp, return_tensors="pt", padding=True, truncation=True, max_length=192).to("cuda")
            lg = model(**enc).logits.float()
            probs[i] = torch.softmax(lg[:, ent], dim=0).cpu().numpy()
    np.savez(OUT / f"nli_zeroshot_test1546{'_smoke' if SMOKE else ''}.npz", ids=np.array(ids), probs=probs,
             label_names=np.array(LABELS))
    json.dump(dict(model=name, hypothesis="This text expresses {label}.", runtime_s=time.time() - t0),
              open(OUT / "g2_nli_envlog.json", "w"), indent=2)


def batches(n, bs, rng=None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for s in range(0, n, bs):
        yield idx[s:s + bs]


def predict(model, tok, texts, bs, maxlen):
    model.eval()
    out = []
    with torch.no_grad():
        for b in batches(len(texts), bs):
            enc = tok([texts[i] for i in b], return_tensors="pt", padding=True, truncation=True,
                      max_length=maxlen).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(**enc).logits.float()
            out.append(torch.softmax(lg, -1).cpu().numpy())
    return np.concatenate(out)


def soft_ce(p, y):
    return float(-(y * np.log(np.clip(p, 1e-12, 1))).sum(1).mean())


def run_finetune(kind: str, seed: int):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    if kind == "roberta":
        name, epochs, bs, lr, maxlen = "FacebookAI/roberta-base", 4, 32, 2e-5, 128
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=28).cuda()
        params = model.parameters()
    else:
        from peft import LoraConfig, get_peft_model
        name, epochs, bs, lr, maxlen = "Qwen/Qwen2.5-7B-Instruct", 2, 16, 1e-4, 128
        tok = AutoTokenizer.from_pretrained(name)
        tok.padding_side = "left"
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=28, dtype=torch.bfloat16)
        model.config.pad_token_id = tok.pad_token_id
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model = model.cuda()
        params = [p for p in model.parameters() if p.requires_grad]
    tr_ids, tr_x, tr_y = load("train")
    va_ids, va_x, va_y = load("validation")
    te_ids, te_x, te_y = load("test")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(tr_x) / bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    best, log = (math.inf, None, None), []
    for ep in range(epochs):
        model.train()
        for k, b in enumerate(batches(len(tr_x), bs, rng)):
            enc = tok([tr_x[i] for i in b], return_tensors="pt", padding=True, truncation=True,
                      max_length=maxlen).to("cuda")
            y = torch.tensor(tr_y[b], dtype=torch.float32, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(**enc).logits.float()
            loss = -(y * F.log_softmax(lg, -1)).sum(-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            if k % 200 == 0:
                print(f"{kind} seed{seed} ep{ep} step{k} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
        pv = predict(model, tok, va_x, 64, maxlen)
        vce = soft_ce(pv, va_y)
        log.append(dict(epoch=ep, val_soft_ce=vce))
        print(f"{kind} seed{seed} epoch {ep} val soft-CE {vce:.4f}", flush=True)
        if vce < best[0]:
            best = (vce, ep, predict(model, tok, te_x, 64, maxlen))   # test predictions of the dev-selected epoch
    tag = f"{kind}_ft_seed{seed}{'_smoke' if SMOKE else ''}"
    np.savez(OUT / f"{tag}_test1546.npz", ids=np.array(te_ids), probs=best[2], label_names=np.array(LABELS))
    json.dump(dict(model=name, kind=kind, seed=seed, epochs=epochs, batch=bs, lr=lr, maxlen=maxlen,
                   selected_epoch=best[1], val_log=log, n_train=len(tr_x), n_val=len(va_x),
                   runtime_s=time.time() - t0, gpu=torch.cuda.get_device_name(0), torch=torch.__version__),
              open(OUT / f"g2_{tag}_envlog.json", "w"), indent=2)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.40, 0)   # shared GPU: leave room for other projects
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "nli":
        run_nli()
    else:
        run_finetune(sys.argv[1], int(sys.argv[2]))
