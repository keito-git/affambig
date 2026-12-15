"""
g1_qwen_scoring.py  (INS-D-26-9341 revision; R1 comment 5)

Zero-shot Qwen2.5-7B-Instruct label distributions on the GoEmotions TEST instances (N=1,546)
with two scoring conventions that avoid the first-token collision of the submitted paper:

  fullseq : P(label) proportional to prod_t P(token_t | prompt, previous label tokens) * P(<|im_end|> | ...)
            i.e. the probability of generating the complete label string and then stopping.
  option  : labels presented as options with single-token identifiers (A-Z, a, b);
            P(label) proportional to P(identifier | prompt).

The prompt for fullseq is the submitted prompt verbatim. Inference is greedy-free (pure scoring).
Outputs: out/qwen_fullseq_test1546.npz, out/qwen_option_test1546.npz, out/g1_envlog.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/root/ins_aura_rev1")
LABELS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring",
          "confusion", "curiosity", "desire", "disappointment", "disapproval",
          "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
          "joy", "love", "nervousness", "optimism", "pride", "realization",
          "relief", "remorse", "sadness", "surprise", "neutral"]
IDS = [chr(ord("A") + i) for i in range(26)] + ["a", "b"]
SYSTEM = ("You are an emotion classification assistant. "
          "Given a text, you must output ONLY a single emotion label from the following list:\n"
          "{labels}\nOutput exactly one label from this list, nothing else.")
USER = "Text: {text}\nEmotion label:"
SYSTEM_OPT = ("You are an emotion classification assistant. Given a text, choose the single emotion "
              "that best describes it from the options below. Answer with the option letter only.\n{options}")
USER_OPT = "Text: {text}\nAnswer:"
MODEL = "Qwen/Qwen2.5-7B-Instruct"


def main():
    t0 = time.time()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    df = pd.read_parquet(ROOT / "in/goemotions_test1546.parquet")
    if len(sys.argv) > 1 and sys.argv[1] == "--smoke":
        df = df.head(8)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    label_tok = [tok.encode(l, add_special_tokens=False) + [end_id] for l in LABELS]
    id_tok = [tok.encode(i, add_special_tokens=False) for i in IDS]
    assert all(len(t) == 1 for t in id_tok), "option identifiers must be single tokens"
    id_tok = [t[0] for t in id_tok]
    assert len(set(id_tok)) == 28

    full = np.zeros((len(df), 28))
    opt = np.zeros((len(df), 28))
    options = "\n".join(f"{i}. {l}" for i, l in zip(IDS, LABELS))
    with torch.no_grad():
        for r, text in enumerate(df["text"].tolist()):
            # --- fullseq: batch the 28 continuations after a shared prompt
            msgs = [{"role": "system", "content": SYSTEM.format(labels=", ".join(LABELS))},
                    {"role": "user", "content": USER.format(text=text)}]
            p_ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
            seqs = [p_ids + lt for lt in label_tok]
            L = max(len(s) for s in seqs)
            inp = torch.full((28, L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((28, L), dtype=torch.long)
            for j, s in enumerate(seqs):
                inp[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            logits = model(input_ids=inp.cuda(), attention_mask=att.cuda()).logits.float()
            lp = torch.log_softmax(logits, dim=-1)
            P = len(p_ids)
            for j, lt in enumerate(label_tok):
                pos = torch.arange(P - 1, P - 1 + len(lt), device=lp.device)
                full[r, j] = lp[j, pos, torch.tensor(lt, device=lp.device)].sum().item()
            # --- option identifiers
            msgs_o = [{"role": "system", "content": SYSTEM_OPT.format(options=options)},
                      {"role": "user", "content": USER_OPT.format(text=text)}]
            o_ids = tok.apply_chat_template(msgs_o, add_generation_prompt=True)
            lo = torch.log_softmax(model(input_ids=torch.tensor([o_ids]).cuda()).logits[0, -1].float(), -1)
            opt[r] = lo[id_tok].cpu().numpy()
            if r % 100 == 0:
                print(f"{r}/{len(df)} {time.time()-t0:.0f}s", flush=True)

    def softmax(x):
        x = x - x.max(1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(1, keepdims=True)

    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    tag = "_smoke" if len(df) == 8 else ""
    np.savez(out / f"qwen_fullseq_test1546{tag}.npz", ids=df["id"].values, probs=softmax(full), logp=full,
             label_names=np.array(LABELS))
    np.savez(out / f"qwen_option_test1546{tag}.npz", ids=df["id"].values, probs=softmax(opt), logp=opt,
             label_names=np.array(LABELS), option_ids=np.array(IDS))
    json.dump(dict(model=MODEL, n=len(df), runtime_s=time.time() - t0, torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(0), system_fullseq=SYSTEM, user_fullseq=USER,
                   system_option=SYSTEM_OPT, user_option=USER_OPT, option_ids=IDS),
              open(out / f"g1_envlog{tag}.json", "w"), indent=2)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
