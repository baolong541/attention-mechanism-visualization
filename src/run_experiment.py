# -*- coding: utf-8 -*-
"""运行中文指代注意力实验，保存每题完整注意力矩阵与模型回答。

流程：
  1. 读取 data/formal_48.csv，展开为 96 个提示（每题两种选项顺序）；
  2. 用 Qwen2.5-0.5B-Instruct 做一次前向，导出 [24 层, 14 头, N, N] 注意力矩阵；
  3. 用 greedy 解码得到回答，严格判分；
  4. 保存 results_run/matrices/<id>.npz 与 results_run/model_answers.csv。

用法（在仓库根目录执行）：
    python src/run_experiment.py --limit 2          # 先跑 2 个提示做快速验证
    python src/run_experiment.py                    # 跑完整 96 个提示（CPU 约数分钟）
"""
import argparse
import csv
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from corpus import iter_prompts, load_corpus

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT_DIR = "results_run"


def token_span_positions(offsets, start, end):
    """返回与字符区间 [start, end) 相交的 token 位置。"""
    return np.array(
        [i for i, (a, b) in enumerate(offsets) if a < end and b > start],
        dtype=np.int32,
    )


def locate_positions(tok, text, sentence, pronoun, first, second):
    """计算句子、代词、两个姓名（原句与选项）对应的 token 位置。"""
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]

    s0 = text.find(sentence)
    if s0 < 0:
        raise ValueError("渲染后的提示中找不到原句")
    s1 = s0 + len(sentence)
    sentence_positions = token_span_positions(offsets, s0, s1)

    pronoun_char = s0 + sentence.rfind(pronoun)
    pronoun_positions = token_span_positions(offsets, pronoun_char, pronoun_char + len(pronoun))
    if len(pronoun_positions) != 1:
        raise ValueError(f"代词应恰好对应 1 个 token，实际 {pronoun_positions.tolist()}")

    def name_positions(name, in_sentence=True):
        if in_sentence:
            p = sentence.find(name)
            if p < 0:
                raise ValueError(f"原句中找不到姓名：{name}")
            return token_span_positions(offsets, s0 + p, s0 + p + len(name))
        # 选项中的姓名：从问题部分开始找 “姓名”
        p = text.find("“" + name + "”", s1)
        if p < 0:
            raise ValueError(f"问题中找不到选项姓名：{name}")
        p += 1
        return token_span_positions(offsets, p, p + len(name))

    return {
        "sentence_positions": sentence_positions,
        "pronoun_positions": pronoun_positions,
        "xiaoming_positions": name_positions("小明", True),
        "xiaohong_positions": name_positions("小红", True),
        "option_xiaoming_positions": name_positions("小明", False),
        "option_xiaohong_positions": name_positions("小红", False),
        "offsets": offsets,
    }


def load_model(model_id, device):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()
    model.to(device)
    return tok, model


def run_one(tok, model, item, device):
    """对单个提示做一次前向 + greedy 生成，返回 npz 字段与统计。"""
    messages = [{"role": "user", "content": item["prompt"]}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    enc = tok(text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
    offsets = np.asarray(enc["offset_mapping"][0], dtype=np.int32)
    enc = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device)}

    pos = locate_positions(tok, text, item["sentence"], item["pronoun"], item["first"], item["second"])

    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    # out.attentions: tuple(layers) of [1, heads, N, N]
    attention = np.stack([a[0].float().cpu().numpy() for a in out.attentions]).astype(np.float32)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=16,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            use_cache=True,
            pad_token_id=pad_id,
        )
    prompt_len = enc["input_ids"].shape[1]
    generated_ids = gen[0][prompt_len:].cpu().numpy().astype(np.int64)
    answer = tok.decode(generated_ids, skip_special_tokens=True).strip()

    token_text = [text[int(a):int(b)].replace("\n", "↵") for a, b in offsets]
    max_row_sum_error = float(np.abs(attention.sum(axis=-1) - 1.0).max())
    max_future_weight = float(np.triu(attention, k=1).max())

    fields = {
        "input_ids": enc["input_ids"][0].cpu().numpy().astype(np.int64),
        "offsets": offsets,
        "token_text": np.array(token_text),
        "rendered_prompt": np.array(text),
        "id": np.array(item["id"]),
        "base_id": np.array(item["base_id"]),
        "scene": np.array(item["scene"]),
        "context": np.array(item["context"]),
        "name_order": np.array(item["name_order"]),
        "sentence": np.array(item["sentence"]),
        "pronoun": np.array(item["pronoun"]),
        "gold": np.array(item["gold"]),
        "option_order": np.array(item["option_order"]),
        "first": np.array(item["first"]),
        "second": np.array(item["second"]),
        "attention": attention,
        "answer": np.array(answer),
        "generated_ids": generated_ids,
    }
    for key in ("sentence_positions", "pronoun_positions", "xiaoming_positions",
                "xiaohong_positions", "option_xiaoming_positions", "option_xiaohong_positions"):
        fields[key] = pos[key]

    q = int(pos["pronoun_positions"][0])
    stats = {
        "id": item["id"],
        "scene": item["scene"],
        "context": item["context"],
        "name_order": item["name_order"],
        "sentence": item["sentence"],
        "pronoun": item["pronoun"],
        "gold": item["gold"],
        "base_id": item["base_id"],
        "option_order": item["option_order"],
        "first": item["first"],
        "second": item["second"],
        "answer": answer,
        "valid": int(answer in (item["first"], item["second"])),
        "correct": int(answer == item["gold"]),
        "chose_last": int(answer == item["second"]),
        "prompt_tokens": int(len(token_text)),
        "pronoun_index": q,
        "distance_ming": int(pos["pronoun_positions"][0] - pos["xiaoming_positions"][-1]),
        "distance_hong": int(pos["pronoun_positions"][0] - pos["xiaohong_positions"][-1]),
        "max_row_sum_error": max_row_sum_error,
        "max_future_weight": max_future_weight,
        "matrix_file": f"matrices/{item['id']}.npz",
    }
    return fields, stats


def main():
    ap = argparse.ArgumentParser(description="中文指代注意力实验：保存完整注意力矩阵与回答")
    ap.add_argument("--model", default=MODEL_ID, help="模型名或本地路径")
    ap.add_argument("--corpus", default="data/formal_48.csv", help="语料 CSV")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个提示（0 表示全部 96 个）")
    ap.add_argument("--device", default="cpu", help="cpu 或 cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not Path(args.corpus).is_file():
        raise SystemExit(f"找不到语料文件：{args.corpus}")

    torch.manual_seed(args.seed)
    Path("results_run/matrices").mkdir(parents=True, exist_ok=True)

    rows = load_corpus(args.corpus)
    prompts = list(iter_prompts(rows))
    if args.limit > 0:
        prompts = prompts[: args.limit]

    tok, model = load_model(args.model, args.device)
    print(f"model={args.model} | device={args.device} | prompts={len(prompts)}")

    stats_rows = []
    t0 = time.time()
    for i, item in enumerate(prompts, 1):
        sid = item["id"]
        fields, stats = run_one(tok, model, item, args.device)
        np.savez_compressed(f"results_run/matrices/{sid}.npz", **fields)
        stats_rows.append(stats)
        print(f"[{i:02d}/{len(prompts)}] {sid} | answer={stats['answer']!r} "
              f"| correct={stats['correct']} | chose_last={stats['chose_last']} "
              f"| row_sum_err={stats['max_row_sum_error']:.2e}")

    answer_cols = ["id", "scene", "context", "name_order", "sentence", "pronoun", "gold",
                   "base_id", "option_order", "first", "second", "answer", "valid", "correct",
                   "chose_last", "prompt_tokens", "pronoun_index", "distance_ming", "distance_hong",
                   "max_row_sum_error", "max_future_weight", "matrix_file"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=answer_cols, lineterminator="\n")
    w.writeheader()
    for r in stats_rows:
        w.writerow(r)
    Path("results_run/model_answers.csv").write_text(buf.getvalue(), encoding="utf-8-sig")

    meta = {
        "model": args.model,
        "device": args.device,
        "seed": args.seed,
        "dtype": "float32",
        "attention": "eager",
        "decoding": {"do_sample": False, "num_beams": 1, "max_new_tokens": 16},
        "prompts": len(prompts),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path("results_run/run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"done: {len(prompts)} prompts -> results_run ({meta['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
