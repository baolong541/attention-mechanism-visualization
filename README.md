# 注意力机制可视化：Qwen2.5-0.5B 中文指代实验

> 把大模型读句子时的注意力权重导出来、画出来：它到底在看谁？这些权重又是否决定了它的答案？

本仓库包含完整的可复现实验代码、48 句中文指代语料、汇总数据、图表与离线交互网站（Attention Atlas）。

---

## 一、项目做了什么

我们构造了 **6 个情境 × 8 个变体 = 48 个中文指代句**，每题两种选项顺序，共 **96 个提示**，输入本地 **Qwen2.5-0.5B-Instruct**（24 层 × 14 个注意力头），一次前向导出完整的 `[24, 14, N, N]` 注意力矩阵，并记录模型的回答。

四个最小对照（每次只改一处）：

| 变体 | 改动 | 标准答案 |
|---|---|---|
| A 只换代词 | 他 → 她 | 应改变（小明 → 小红） |
| B 只换人物顺序 | 小明/小红 互换位置 | 不变 |
| C 只移动背景句 | 背景句移到人物句之后 | 不变 |
| D 只交换选项顺序 | 小明在前 ↔ 小红在前 | 不变 |

## 二、核心发现

| 指标 | 结果 |
|---|---|
| 严格正确率 | 49/96（51.0%），与随机水平相当 |
| 选择最后一个选项 | 95/96（99.0%）；只交换选项顺序改答 47/48（97.9%） |
| 代词行：正确姓名权重更高 | 36/48（75.0%）；第 14 层 43/48；第 12 层 36/48 |
| 单个注意力头最高 | 第 12 层第 2 头 48/48；第 10 层第 13 头 48/48 |
| 作答前末行：正确姓名权重更高 | 48/96（50.0%） |
| 回答与权重更高姓名一致 | 49/96（51.0%） |
| 固定首字“小”测试 | 换代词 +8.81 个百分点；换选项顺序 −69.63 个百分点 |
| 注意力集中到句首（Attention Sink） | 28/336 个“层 × 头”≥80% 权重给首 token；135/336 ≥50% |
| 技术核验 | 行和最大误差 5.58e-7；未来位置权重为 0 |

**一句话结论**：模型内部在代词行上已经“看对了”（75% 偏向正确姓名，单头可达 48/48），但最终回答几乎完全被选项顺序主导（95/96 选最后一项）——注意力是信息读取的路径，不等于决策本身。

![主图：第 12 层第 2 头的代词行注意力](results/figures/01_hero_F01a_L12_H02.png)

![对照：只改代词，注意力从「小明」搬向「小红」](results/figures/02_pair_he_she_F01a_F02a_L12_H02.png)

## 三、仓库结构

```
├─ src/
│  ├─ corpus.py          语料读取与 96 个提示构造
│  ├─ run_experiment.py  运行模型，保存注意力矩阵与回答
│  ├─ analyze.py         汇总统计（层/头/配对/摘要）
│  └─ matrix_tools.py    从 npz 导出带 token 标签的 n×n 表
├─ examples/
│  └─ attention_nxn.py   任意句子打印 n×n 注意力表（极简示例）
├─ data/
│  ├─ formal_48.csv      48 个基础句子（6 情境 × 8 变体）
│  └─ samples/           两个样例矩阵 F01a.npz / F02a.npz
├─ results/
│  ├─ summary.txt、score_by_group.csv、pair_summary.csv、pronoun_pairs.csv、
│  │  layer_summary.csv、head_summary.csv、head_scatter.csv、alignment.csv、
│  │  decision_probe.csv、model_answers.csv、pairs.csv、run_manifest.json
│  ├─ figures/           6 张定稿图（热力图、对照、Top-5、多头、散点、Sink）
│  ├─ animation/         24 层注意力 GIF 与静态 poster
│  ├─ records/           层头筛选记录、原始矩阵质检与文件哈希
│  └─ attention_atlas.html  离线交互网站（支持导入自己的 npz）
├─ docs/
│  ├─ data_readme.md     数据口径与编号说明
│  └─ visualization_pack.md  可视化包说明
├─ requirements.txt
└─ LICENSE
```

## 四、快速开始

```bash
pip install -r requirements.txt
```

### 1. 复现实验

```bash
# 先跑 2 个提示做快速验证
python src/run_experiment.py --limit 2

# 跑完整 96 个提示（CPU 约数分钟）
python src/run_experiment.py
```

默认使用 HuggingFace 模型 `Qwen/Qwen2.5-0.5B-Instruct`；若已从 ModelScope 下载到本地，可用 `--model /path/to/Qwen2.5-0.5B-Instruct` 指定。
输出写入 `results_run/matrices/<id>.npz` 与 `results_run/model_answers.csv`。

> 完整 96 个矩阵约 641MB，未随仓库提交；脚本可完全重新生成。仓库 `data/samples/` 附两个样例矩阵（F01a、F02a），可直接用于下面的工具与绘图练习。

### 2. 汇总统计

```bash
python src/analyze.py --run results_run
```

输出 `results_run/analysis/`：`score_by_group.csv`、`layer_summary.csv`、`head_summary.csv`、`pronoun_pairs.csv`、`summary.txt`。

### 3. 导出热力图矩阵（n×n 表）

```bash
python src/matrix_tools.py results_run F01a --layer 12 --head 2 --scope sentence --compare F02a
```

会在 `results_run/heatmaps/` 下导出 F01a、F02a 以及 F01a − F02a 的矩阵 CSV 与代词行排名。
（`--head mean` 表示 14 头平均；`--scope sentence` 只裁切原句范围，不重新归一化。）

### 4. 打开交互网站

直接用浏览器打开 `results/attention_atlas.html`（离线单文件，无需联网）。

- 点击 **「加载默认示例数据 →」** 即可进入内置图谱（F01a–F04a 四个核心 prompt 与 336 个层头汇总），包含热力图 + Top-5、他/她对照、层间对比、多头对比、头特征散点、Attention Sink 六个视图；
- 也可以点击 **「选择 NPZ 文件」** 导入自己跑出的 `.npz`，或选择包含 `matrices/` 的结果文件夹批量导入；若文件夹同时含 `head_scatter.csv`，散点与 Sink 视图会自动更新；
- 文件只在浏览器本地解析，不上传服务器；仅支持与脚本一致的 24 层 × 14 头矩阵。

### 5. 极简示例

```bash
python examples/attention_nxn.py --sentence "小明把书给小红，因为他要考试。" --layer 12 --head 2
```

## 五、实验口径

- 模型：`Qwen2.5-0.5B-Instruct`，24 层，每层 14 个注意力头
- 精度与设备：`float32`，CPU
- 注意力实现：`attn_implementation="eager"`，`output_attentions=True`
- 解码：greedy（`do_sample=False`，`num_beams=1`，`max_new_tokens=16`）
- 提示模板：

  ```
  句子：{sentence}
  问题：最后一句中的人称代词指谁？请只回答“{first}”或“{second}”。
  ```

- 矩阵形状：`[24, 14, N, N]`，行 = Query，列 = Key；因果掩码下为上三角为 0、每行和为 1
- 复现环境：Python 3.10+；原实验使用 torch 2.16.0+cpu、transformers 5.27.1；本仓库脚本在 transformers 4.57.6 下逐 token、逐位置复现一致（注意力最大数值差约 2.6e-5）

更多口径见 [docs/data_readme.md](docs/data_readme.md)。

## 六、局限

- 仅测试单个 0.5B 小模型、单一中文指代任务（48 句 / 96 个提示）
- 统计为描述性结果：重复变体与 336 个“层 × 头”组合不独立
- 只观察、不干预：注意力权重不等于因果重要性（Jain & Wallace, 2019）
- 选项顺序偏置未被消除，准确率不能直接当作指代能力

## 七、参考文献

1. Bahdanau D, Cho K, Bengio Y. *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR, 2015.
2. Vaswani A, Shazeer N, Parmar N, et al. *Attention Is All You Need*. NeurIPS, 2017.
3. Jain S, Wallace B C. *Attention is not Explanation*. NAACL-HLT, 2019: 3543–3556.

## 许可证

[MIT](LICENSE)
