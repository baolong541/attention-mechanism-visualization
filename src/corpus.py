# -*- coding: utf-8 -*-
"""语料读取与提示构造。

data/formal_48.csv 含 6 个情境 × 8 个变体 = 48 个基础句子。
每个句子生成两种选项顺序（a: 小明在前；b: 小红在前），共 96 个提示。
"""
import csv

PROMPT_TEMPLATE = "句子：{sentence}\n问题：最后一句中的人称代词指谁？请只回答“{first}”或“{second}”。"

# (后缀, 第一个选项, 第二个选项)
OPTION_ORDERS = (
    ("a", "小明", "小红"),
    ("b", "小红", "小明"),
)

REQUIRED_FIELDS = ("id", "scene", "context", "name_order", "sentence", "pronoun", "gold")


def load_corpus(path):
    """读取 formal_48.csv，返回基础句子列表。"""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"语料为空：{path}")
    missing = [k for k in REQUIRED_FIELDS if k not in rows[0]]
    if missing:
        raise ValueError(f"语料缺少字段：{missing}")
    return rows


def iter_prompts(rows):
    """把 48 个基础句子展开为 96 个提示（a/b 两种选项顺序）。"""
    for row in rows:
        for suffix, first, second in OPTION_ORDERS:
            yield {
                "id": row["id"] + suffix,
                "base_id": row["id"],
                "scene": row["scene"],
                "context": row["context"],
                "name_order": row["name_order"],
                "sentence": row["sentence"],
                "pronoun": row["pronoun"],
                "gold": row["gold"],
                "option_order": "MH" if first == "小明" else "HM",
                "first": first,
                "second": second,
                "prompt": PROMPT_TEMPLATE.format(
                    sentence=row["sentence"], first=first, second=second
                ),
            }
