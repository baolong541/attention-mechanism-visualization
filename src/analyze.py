# -*- coding: utf-8 -*-
"""从 run_experiment.py 的输出计算汇总统计（仅依赖 NumPy）。

用法（在仓库根目录执行）：
    python src/analyze.py --run results_run

输出写入 results_run/analysis/：
    score_by_group.csv   各条件正确率、选择最后一项比例
    layer_summary.csv    每层（跨 14 头平均）代词行偏向正确姓名的统计
    head_summary.csv     每个 层×头 组合的代词行统计
    pronoun_pairs.csv    他/她 对照的权重差
    summary.txt          核心数字摘要
"""
import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ANALYSIS_DIR = "results_run/analysis"


def read_answers(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    Path(f"results_run/analysis/{name}").write_text(buf.getvalue(), encoding="utf-8-sig")


def score_by_group(answers):
    def summarize(rows):
        n = len(rows)
        valid = [r for r in rows if r["valid"] == "1"]
        correct = sum(int(r["correct"]) for r in rows)
        chose_last = sum(int(r["chose_last"]) for r in rows)
        return [
            n, correct, correct / n if n else 0.0,
            n - len(valid),
            sum(1 for r in rows if r["answer"] == "小明"),
            sum(1 for r in rows if r["answer"] == "小红"),
            chose_last,
            chose_last / len(valid) if valid else 0.0,
        ]

    out = []
    out.append(["overall", "all", *summarize(answers)])
    for group, key in (("pronoun", "pronoun"), ("name_order", "name_order"),
                       ("option_order", "option_order"), ("context", "context"), ("scene", "scene")):
        levels = sorted({r[key] for r in answers})
        for lv in levels:
            out.append([group, lv, *summarize([r for r in answers if r[key] == lv])])
    header = ["group", "level", "n", "correct", "accuracy", "invalid",
              "chose_ming", "chose_hong", "chose_last", "last_rate_among_valid"]
    write_csv("score_by_group.csv", header, out)
    return out


def load_base_sentences(run_dir, answers):
    """每个基础句取 a 变体（代词行在选项之前，a/b 相同）。"""
    base_ids = []
    for r in answers:
        if r["id"].endswith("a") and r["base_id"] not in base_ids:
            base_ids.append(r["base_id"])
    samples = []
    for bid in base_ids:
        z = np.load(f"{run_dir}/matrices/{bid}a.npz", allow_pickle=False)
        q = int(z["pronoun_positions"][0])
        xm = z["xiaoming_positions"]
        xh = z["xiaohong_positions"]
        att = z["attention"]  # [24, 14, N, N]
        xm_w = att[:, :, q, :][:, :, xm].sum(axis=-1)  # [24, 14]
        xh_w = att[:, :, q, :][:, :, xh].sum(axis=-1)
        gold = str(z["gold"])
        gold_w = xm_w if gold == "小明" else xh_w
        other_w = xh_w if gold == "小明" else xm_w
        samples.append({
            "base_id": bid, "gold": gold,
            "gold_w": gold_w.astype(np.float64),
            "other_w": other_w.astype(np.float64),
            "xm_w": xm_w.astype(np.float64),
            "xh_w": xh_w.astype(np.float64),
            "max_row_sum_error": float(np.abs(att.sum(-1) - 1.0).max()),
            "max_future_weight": float(np.triu(att, k=1).max()),
        })
    return samples


def layer_and_head_summaries(samples):
    n = len(samples)
    L, H = 24, 14
    layer_rows, head_rows = [], []
    for l in range(L):
        gold = np.array([s["gold_w"][l].mean() for s in samples])
        other = np.array([s["other_w"][l].mean() for s in samples])
        margin = gold - other
        layer_rows.append([
            "pronoun", l + 1, n, int((margin > 1e-8).sum()), int((np.abs(margin) <= 1e-8).sum()),
            float(margin.mean()), float((gold + other).mean()), float(gold.mean()),
        ])
        for h in range(H):
            gold_h = np.array([s["gold_w"][l, h] for s in samples])
            other_h = np.array([s["other_w"][l, h] for s in samples])
            margin_h = gold_h - other_h
            head_rows.append([
                "pronoun", l + 1, h, n,
                int((margin_h > 1e-8).sum()), int((np.abs(margin_h) <= 1e-8).sum()),
                float(margin_h.mean()), float((gold_h + other_h).mean()), float(gold_h.mean()),
            ])
    write_csv("layer_summary.csv",
              ["query_kind", "layer_1_based", "n", "gold_higher", "ties",
               "mean_gold_margin", "mean_names_total", "mean_gold_weight"], layer_rows)
    write_csv("head_summary.csv",
              ["query_kind", "layer_1_based", "head_0_based", "n", "gold_higher", "ties",
               "mean_gold_margin", "mean_names_total", "mean_gold_weight"], head_rows)
    return layer_rows, head_rows


def pronoun_pair_summary(samples):
    by_id = {s["base_id"]: s for s in samples}
    ids = sorted(by_id)
    rows = []
    diffs = []
    for he, she in zip(ids[0::2], ids[1::2]):
        a, b = by_id[he], by_id[she]
        mh_he = float((a["xm_w"] - a["xh_w"]).mean())
        mh_she = float((b["xm_w"] - b["xh_w"]).mean())
        d = mh_he - mh_she
        diffs.append(d)
        rows.append([he, she, mh_he, mh_she, d])
    write_csv("pronoun_pairs.csv",
              ["base_he", "base_she", "ming_minus_hong_he", "ming_minus_hong_she",
               "diff_he_minus_she"], rows)
    return rows, float(np.mean(diffs)) if diffs else 0.0


def main():
    ap = argparse.ArgumentParser(description="汇总注意力实验统计")
    ap.add_argument("--run", default="results_run", help="run_experiment.py 的输出目录")
    args = ap.parse_args()

    Path("results_run/analysis").mkdir(parents=True, exist_ok=True)
    answers = read_answers(f"{args.run}/model_answers.csv")
    groups = score_by_group(answers)
    samples = load_base_sentences(args.run, answers)
    layer_rows, head_rows = layer_and_head_summaries(samples)
    pair_rows, mean_pair_diff = pronoun_pair_summary(samples)

    overall = groups[0]
    best_layer = max(layer_rows, key=lambda r: (r[3], r[5]))
    top_heads = sorted(head_rows, key=lambda r: (-r[4], -r[6]))[:5]
    sent_margin = np.array([(s["gold_w"] - s["other_w"]).mean() for s in samples])
    sent_gold = np.array([s["gold_w"].mean() for s in samples])
    sent_names = np.array([(s["gold_w"] + s["other_w"]).mean() for s in samples])
    overall_gold_higher = int((sent_margin > 1e-8).sum())
    lines = [
        "中文指代与注意力 / 汇总统计",
        f"提示数：{len(answers)}；基础句：{len(samples)}",
        "",
        "一、回答",
        f"严格正确：{overall[3]}/{overall[2]}（{overall[4] * 100:.1f}%）",
        f"选择最后一个选项：{overall[8]}/{overall[2]}（{overall[9] * 100:.1f}%）",
        "",
        "二、代词行注意力（跨 24 层 × 14 头平均）",
        f"正确姓名权重更高：{overall_gold_higher}/{len(samples)}"
        f"（{overall_gold_higher / len(samples) * 100:.1f}%）",
        f"两名合计权重均值：{sent_names.mean():.6f}；正确姓名权重均值：{sent_gold.mean():.6f}",
        f"正确姓名 − 另一姓名 权重差均值：{sent_margin.mean():+.6f}",
        f"最强层：第 {best_layer[1]} 层，正确姓名更高 {best_layer[3]}/{len(samples)}，"
        f"权重差均值 {best_layer[5]:+.6f}",
        "单头最高（前 5）：",
    ]
    for r in top_heads:
        lines.append(f"  第 {r[1]} 层 第 {r[2]} 头：{r[4]}/{len(samples)}，权重差均值 {r[6]:+.6f}")
    lines += [
        "",
        "三、他 / 她 对照",
        f"小明−小红 权重差（他版 − 她版）均值：{mean_pair_diff:+.6f}（{len(pair_rows)} 对）",
        "",
        "四、技术核验",
        f"注意力行和最大误差：{max(s['max_row_sum_error'] for s in samples):.2e}",
        f"未来位置最大权重：{max(s['max_future_weight'] for s in samples):.2e}",
        "",
        "说明：以上均为描述性统计；重复变体与层/头不独立，注意力权重不证明因果。",
    ]
    Path("results_run/analysis/summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
