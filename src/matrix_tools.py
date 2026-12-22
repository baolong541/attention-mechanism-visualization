"""从本实验的 NPZ 离线导出带位置标签的注意力表，仅依赖 NumPy。"""

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from zipfile import BadZipFile

try:
    import numpy as np
except ImportError:
    sys.exit("未找到 NumPy。请使用运行实验的虚拟环境，或先安装 numpy。")


@dataclass
class Sample:
    name: str
    matrix: np.ndarray
    ids: np.ndarray
    tokens: list[str]
    offsets: np.ndarray
    positions: dict[str, np.ndarray]
    prompt: str | None


def sample_id(value):
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value)
            or PureWindowsPath(value).is_reserved()):
        raise argparse.ArgumentTypeError("请只写样本编号，例如 F01a，不含路径或扩展名。")
    return value


def head_id(value):
    if value in ("mean", "max"):
        return value
    if value in map(str, range(14)):
        return int(value)
    raise argparse.ArgumentTypeError("注意力头须为 0 至 13、mean 或 max。")


def read_sample(root, name, layer, head, scope):
    path = root / "matrices" / f"{name}.npz"
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"找不到普通文件 {path}，请确认结果目录及样本编号。")
    with np.load(path, allow_pickle=False) as data:
        ids, texts, offsets = data["input_ids"], data["token_text"], data["offsets"]
        n = ids.size
        if (not n or ids.shape != (n,) or ids.dtype.kind not in "iu"
                or texts.shape != (n,) or texts.dtype.kind != "U"
                or offsets.shape != (n, 2) or offsets.dtype.kind not in "iu"):
            raise ValueError(f"{name} 的 token 编号、文字或字符范围不完整。")
        positions = {}
        for field in ("pronoun", "xiaoming", "xiaohong", "sentence"):
            key = field + "_positions"
            if field == "sentence" and key not in data.files:
                if scope == "sentence":
                    raise ValueError(f"{name} 缺少句子位置。旧版结果请用 --scope full。")
                continue
            p = data[key]
            if (p.ndim != 1 or p.size == 0 or p.dtype.kind not in "iu"
                    or p.min() < 0 or p.max() >= n or np.any(p[1:] <= p[:-1])):
                raise ValueError(f"{name} 的 {key} 须为有效、严格递增的零基位置。")
            positions[field] = p
        if "sentence" in positions:
            for field in ("pronoun", "xiaoming", "xiaohong"):
                if not np.isin(positions[field], positions["sentence"]).all():
                    raise ValueError(f"{name} 的 {field} 位置在句子范围之外。")
        attention = data["attention"]
        if attention.shape != (24, 14, n, n) or attention.dtype.kind != "f":
            raise ValueError(f"{name} 的矩阵形状应为 (24, 14, {n}, {n})，实际为 {attention.shape}。")
        heads = attention[layer - 1]
        if (not np.isfinite(heads).all() or heads.min() < 0
                or not np.allclose(heads.sum(axis=-1), 1, atol=1e-5, rtol=0)
                or np.triu(heads, k=1).max() > 1e-6):
            raise ValueError(f"{name} 第 {layer} 层不满足因果注意力的数值或行和要求。")
        if head == "mean":
            matrix = heads.mean(axis=0, dtype=np.float64)
        elif head == "max":
            matrix = heads.max(axis=0)
        else:
            matrix = heads[head].copy()
        prompt = str(data["rendered_prompt"].item()) if "rendered_prompt" in data.files else None
    return Sample(name, matrix, ids, texts.tolist(), offsets, positions, prompt)


def verify_pair(a, b):
    """完整输入逐位置校验，先校验再裁切。"""
    failure = f"不能作差 {a.name} − {b.name}。"
    if not np.array_equal(a.offsets, b.offsets):
        raise ValueError(failure + "完整输入的 token 数量或字符边界不同。")
    if (a.positions.keys() != b.positions.keys()
            or any(not np.array_equal(p, b.positions[k]) for k, p in a.positions.items())):
        raise ValueError(failure + "句子、代词或人名的位置不一致。")
    pronoun = a.positions["pronoun"]
    if len(pronoun) != 1:
        raise ValueError(failure + "要求句中代词对应一个可核对的 token。")
    if a.prompt is not None or b.prompt is not None:
        if a.prompt is None or b.prompt is None or len(a.prompt) != len(b.prompt):
            raise ValueError(failure + "完整提示文本不对应。")
        differences = [i for i, (x, y) in enumerate(zip(a.prompt, b.prompt)) if x != y]
        start, end = a.offsets[pronoun[0]]
        if (len(differences) != 1 or not start <= differences[0] < end
                or {a.prompt[differences[0]], b.prompt[differences[0]]} != {"他", "她"}):
            raise ValueError(failure + "完整提示只能在标出的代词位置互换“他”和“她”。")
    for i, (x, y) in enumerate(zip(a.tokens, b.tokens, strict=True)):
        if i != pronoun[0]:
            if a.ids[i] != b.ids[i] or x != y:
                raise ValueError(failure + f"代词以外的位置 {i} 不同，不能一一对应。")
        else:
            changes = [(u, v) for u, v in zip(x, y) if u != v]
            if (a.ids[i] == b.ids[i] or len(x) != len(y)
                    or changes not in ([("他", "她")], [("她", "他")])):
                raise ValueError(failure + f"位置 {i} 必须且只能有一处“他”和“她”的互换。")


def write_csv(path, rows, echo=False):
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink > 1)):
        raise ValueError(f"为保护原数据，拒绝覆盖链接或特殊文件 {path}。")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        terminal = csv.writer(sys.stdout, lineterminator="\n") if echo else None
        for row in rows:
            writer.writerow(row)
            if terminal:
                terminal.writerow(row)


def export(out, args, a, b=None):
    paired = b is not None
    name = f"{a.name}_minus_{b.name}" if paired else a.name
    prefix = f"{name}_L{args.layer}_H{args.head}_{args.scope}"
    visible = a.positions["sentence"] if args.scope == "sentence" else np.arange(len(a.ids))
    values = a.matrix - b.matrix if paired else a.matrix
    labels = {}
    for i in visible:
        text = a.tokens[i]
        if paired and text != b.tokens[i]:
            text += "/" + b.tokens[i]
        labels[i] = f"{i}·" + text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    metric = {"mean": "跨头均值", "max": "逐格最大值（非概率）"}.get(args.head, f"头{args.head}权重")
    title = f"{a.name} − {b.name}" if paired else name
    print(f"\n{title} | 层 {args.layer} | {metric} | {len(visible)} 个位置")

    def matrix_rows():
        yield [f"行=查询 / 列=键 | {title} | {metric}", *labels.values()]
        for q in visible:
            yield [labels[q], *(format(v, ".10g") for v in values[q, visible])]

    def detail_rows():
        ranking = "按差值绝对值排名" if paired else "按权重排名"
        yield ["查询位置", "查询标签", "键位置", "键标签", "键的角色",
               f"{title} | {metric}", ranking, "前五"]
        for q in a.positions["pronoun"]:
            # 只给可见且不晚于查询位置的键排名，包含代词本身。并列时按位置升序。
            keys = visible[visible <= q]
            order = sorted(keys, key=lambda k: -abs(values[q, k]))
            print(f"  {labels[q]} 前五（{ranking}，含自身） "
                  + "  ".join(f"{labels[k]}={values[q, k]:.5g}" for k in order[:5]))
            for rank, k in enumerate(order, 1):
                roles = [label for field, label in (("xiaoming", "小明"), ("xiaohong", "小红"),
                                                     ("pronoun", "代词")) if k in a.positions[field]]
                yield [q, labels[q], k, labels[k], "/".join(roles) or "其他",
                       format(values[q, k], ".10g"), rank, int(rank <= 5)]

    write_csv(out / f"{prefix}_matrix.csv", matrix_rows(), args.echo)
    write_csv(out / f"{prefix}_pronoun.csv", detail_rows())


def main():
    parser = argparse.ArgumentParser(
        description="从结果目录的 matrices 子目录导出热力图矩阵和代词行明细，均为 UTF-8 BOM CSV。",
        epilog="示例  python matrix_tools.py results F01a --layer 12 --head mean --scope sentence --compare F02a")
    parser.add_argument("results", type=Path, help="含 matrices 子目录的实验结果目录")
    parser.add_argument("sample", type=sample_id, help="样本编号，如 F01a")
    parser.add_argument("--layer", type=int, default=12, help="第 1 至 24 层，默认第 12 层")
    parser.add_argument("--head", type=head_id, default="mean", help="头索引 0 至 13、mean（默认）或 max")
    parser.add_argument("--scope", default="full", help="full（默认）含完整提示，sentence 只保留句子，不重新归一化")
    parser.add_argument("--compare", type=sample_id, help="配对编号。另导出该样本，以及首个样本减去该样本的差值")
    parser.add_argument("--print", action="store_true", dest="echo", help="同时在终端打印完整 CSV 矩阵")
    parser.add_argument("--out", type=Path, help="输出目录，默认在结果目录的 heatmaps 子目录")
    args = parser.parse_args()
    if not 1 <= args.layer <= 24 or args.scope not in ("full", "sentence"):
        parser.error("层号须为 1 至 24，范围须为 full 或 sentence。")
    try:
        root = args.results.resolve()
        out = args.out if args.out is not None else root / "heatmaps"
        if ".." in out.parts or out.is_symlink() or out.resolve().is_relative_to(root / "matrices"):
            raise ValueError("请选择不含上级路径、符号链接且位于原矩阵目录之外的输出目录。")
        out = out.resolve()
        a = read_sample(root, args.sample, args.layer, args.head, args.scope)
        b = None
        if args.compare:
            b = read_sample(root, args.compare, args.layer, args.head, args.scope)
            verify_pair(a, b)
        out.mkdir(parents=True, exist_ok=True)
        print("层号从 1 开始，头及位置从 0 开始。行是查询，列是键。矩阵保留完整输入中的位置编号。")
        if args.scope == "sentence":
            print("仅裁切句子范围，不重新归一化，行和可能小于 1。")
        if args.head == "max":
            print("逐格取不同头的最大值，不构成概率分布。")
        if b:
            print(f"差值方向为 {a.name} 减 {b.name}，先分别选头或聚合，再相减。")
        export(out, args, a)
        if b:
            export(out, args, b)
            export(out, args, a, b)
        print(f"\n已导出到 {out}。*_matrix.csv 用于绘图，*_pronoun.csv 是代词行排名。")
    except PermissionError as exc:
        parser.exit(1, f"无法读写 {exc.filename}，请关闭占用 CSV 的表格软件，或更改输出目录。\n")
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
        parser.exit(1, f"导出失败，请检查结果文件和参数。{exc}\n")


if __name__ == "__main__":
    # 部分 Windows 终端重定向时使用本地代码页，无法显示 ↵ 等符号。
    # 屏幕上用替代字符，CSV 仍然保留 UTF-8 原文。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    main()
