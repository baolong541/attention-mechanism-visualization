# -*- coding: utf-8 -*-
"""极简示例：对任意句子打印某一层/某个注意力头的 n×n 注意力表。

用法：
    python examples/attention_nxn.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --sentence "小明把书给小红，因为他要考试。" --layer 12 --head 2
    # --head mean 表示对 14 个头取平均
"""
import argparse

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--sentence", default="小明把书给小红，因为他要考试。")
    ap.add_argument("--layer", type=int, default=12, help="1~24")
    ap.add_argument("--head", default="0", help="0~13 或 mean")
    ap.add_argument("--max-cols", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()

    enc = tok(args.sentence, return_tensors="pt")
    pieces = [tok.decode([i]) for i in enc["input_ids"][0]]
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    # out.attentions: tuple(layers) of [1, heads, n, n]
    attn = np.stack([a[0].float().numpy() for a in out.attentions])  # [L, H, n, n]
    layer = attn[args.layer - 1]
    matrix = layer.mean(axis=0) if args.head == "mean" else layer[int(args.head)]

    print(f"sentence: {args.sentence}")
    print(f"tokens ({len(pieces)}): " + " | ".join(f"{i}:{p}" for i, p in enumerate(pieces)))
    print(f"matrix: layer {args.layer}, head {args.head}, shape {matrix.shape}")
    show = list(range(min(len(pieces), args.max_cols)))
    print("      " + "".join(f"{pieces[j]:>7}" for j in show))
    for i in show:
        print(f"{pieces[i]:>5} " + "".join(f"{matrix[i, j]:7.3f}" for j in show))


if __name__ == "__main__":
    main()
