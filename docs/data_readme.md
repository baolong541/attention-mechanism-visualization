# 给绘图和数据分析同学

先读 summary.txt，再打开 model_answers.csv 找题号。交接包已包含原始矩阵、题目、统计表和导出工具。画图只需要 NumPy，不需要安装大模型。实际文件夹名取决于运行时的输出目录。

## 从一组对照开始

解压后进入含 matrix_tools.py 和 matrices 的结果文件夹，在地址栏输入 powershell 并回车。在安装了 NumPy 的 Python 里执行以下命令。若命令行只识别 python，请把开头的 py 换为 python。

~~~powershell
py matrix_tools.py . F01a --layer 12 --head mean --scope sentence --compare F02a
~~~

这会在 heatmaps 下导出三组表，分别为 F01a、F02a 和 F01a 减 F02a。每组有完整的选中区域矩阵和代词行排名。试跑包改用 P01a、P02a。附加对照改用 C01a、C02a。

- 层号 1 到 24，头号 0 到 13，token 位置从 0 开始。--head mean 先平均 14 个头，--head 3 选第 3 号头，--head max 对每个格子取最大值，后者的行和一般不为 1。
- --scope full 使用完整聊天输入，--scope sentence 只保留与原句相交的 token，保留原权重，不重新归一化。末尾的标点有时和换行在同一 token 内。--print 额外在终端打印矩阵。
- 原始矩阵纵轴为查询，横轴为键。建议列出第 1、6、12、18、24 层的跨头均值，固定同一色标。全矩阵含聊天角色、系统提示和选项，句内裁切应注明。差图用以零为中心的正负对称色标，只比较除代词外逐 token 对齐的输入。工具会拒绝其他配对。
- 可以额外展示某个有特点的头，注明筛选标准，同时展示平均头对照。选项位置和人物顺序改变时改用汇总权重，不按格相减。

## 先弄清编号

F 是主实验，P 是试跑，C 是选做的标签互换。三组分开统计。F01a 与 F01b 原句相同，a 的选项为“小明、小红”，b 为“小红、小明”。F01a 与 F02a 只改他/她，F01a 与 F03a 只改文中人物顺序，F01a 与 F05a 只移动背景句。完整配对见 pairs.csv。MH 表示小明在前，HM 表示小红在前。

## 读取矩阵

~~~python
import numpy as np
from pathlib import Path

file = Path('matrices/F01a.npz')
with np.load(file, allow_pickle=False) as z:
    a = z['attention']                    # [24, 14, N, N]，float32
    tokens = z['token_text'].tolist()     # ↵ 表示换行
    q = int(z['pronoun_positions'][0])
    keys = z['xiaoming_positions']
    whole = a[11, 3]                     # 第 12 层，3 号头
    averaged = a[11].mean(axis=0)        # 第 12 层，所有头的均值
    print(a.shape, tokens[q], averaged[q, keys].sum())
    print(str(z['rendered_prompt']))
    assert np.allclose(a.sum(axis=-1), 1, atol=1e-5, rtol=0)
~~~

每题 N 不一定相等。用 input_ids、offsets（渲染后提示内字符区间，左闭右开）和 token_text 对齐。sentence_positions 标记原句。xiaoming_positions、xiaohong_positions 只标记原句姓名，option_xiaoming_positions 和 option_xiaohong_positions 单列选项。answer 和 generated_ids 是输出，输入矩阵不含生成过程。特殊 token 可能不是自然语言字符。

## 表格说明

所有 CSV 使用 UTF-8 BOM。比例字段保留 0 到 1 的原值，显示为百分比时再乘 100。空白表示指标无定义。层号为一基，所有头与 token 编号为零基。

| 文件 | 每一行代表什么 | 使用方法 |
|---|---|---|
| model_answers.csv | 一个提示 | answer 保留回答（换行显示为 ↵）。parsed 只接受去掉首尾空白、引号及常用句末标点后恰好等于姓名。valid=0 计错并保留，correct 是严格判分。distance_ming/hong 为代词到姓名末 token 的位置之差。 |
| score_by_group.csv | 各条件或总计 | n 是作答数。accuracy 含无效回答，last_rate_among_valid 仅以合规回答为分母。 |
| pairs.csv、pair_summary.csv | 一对输入、一个对照条件 | 变动列 change。改答率以两次都有效的对数为分母，两次都对率以全部该类对数为分母。各配对类型彼此重叠。 |
| pronoun_pairs.csv | 一组他/她对照，合并后续选项顺序 | diff_he_minus_she = (小明权重−小红权重)他 − (小明权重−小红权重)她。两次都偏小明也可能有正差，不能单凭正值说偏好翻转。 |
| decision_probe.csv | 固定首字“小”后的补充诊断 | p_first_xiao 是输入后首字为“小”的原始概率。p_next_ming 和 p_next_hong 是给定“小”后，“明”和“红”在全词表的概率。ming_share_between_two 是两者内归一化的“明”占比。 |
| candidate_attention.csv | 每个提示、每层、每个头、每个查询位置类型 | 原句姓名的所有 token 权重先求和。names_total 是两人总量，gold_share_between_names 是正确姓名权重除以总量，总量为零留空。另有选项姓名权重。 |
| tokens.csv | 每题每个 token | 对照位置、角色和文字。 |
| layer_summary.csv、head_summary.csv | 一层跨头均值、一个层头组合 | 先在每题内求平均，再统计 gold_higher、ties、mean_gold_margin 等。仅比较两名，不代表全输入 Top-1。 |
| alignment.csv | 回答对错与姓名权重关系的组合 | 列出有效回答的题号，按两类查询行分别列出。样本与同题选项顺序有关。 |
| top5.csv | 每个提示每层的代词行及末行的一个名次 | 先平均 14 个头，再在完整可见前缀上排名，含自身及特殊符号。单头及仅原句的排名可用 matrix_tools.py。 |
| head_metrics.csv、head_scatter.csv | 每个提示每个头、跨提示的每个头 | 可画平均关注距离和熵的散点图。first_key_sum 是第 0 列的和，first_key_mean_excl_q0 更适合跨长度比较。 |
| run_manifest.json | 整次实验 | 记录模型快照、软件、生成参数、源文件和矩阵摘要。 |

## 计算口径

设 A[i,j] 为查询 i 对键 j 的权重。每行的熵为 −Σ A[i,j] log₂ A[i,j]，零项取 0，单位 bit。归一化熵为该值除以 log₂(i+1)。平均关注距离采用 Σ A[i,j] × (i−j)，单位为 token。mean_peak 取每行最大值后平均。除了首列总和，head_metrics 中所有均值都按完整提示的第 1 到 N−1 行计算，排除只能关注自身的第 0 行。首列高权重仅是观察线索。

pronoun 表示句中代词查询行。后面的选项对它不可见，层/头总表先对同句两次结果平均，正式实验 n=48。final_prompt 表示作答前最后一个输入位置，选项已可见，n=96。权重差绝对值不超过 1e−8 记平局。全层全头比较时，各层和各头等权。权重很小时要同时报告原值，不能将两姓名内的占比写成总注意力比例。注意力与回答的一致率在作答层面计算，排除无法解析和两姓名平局的记录。

本实验只做描述性统计。6 个情境的重复变体不能看作 96 个独立样本，336 个层头组合也不独立。权重大小不能证明决策原因。标签互换组 C01 至 C04 只和 F01 至 F04 的同后缀结果对照，不混入总正确率。

## 为什么额外检查“小”之后的位置

本次分词中，两个姓名同以“小”开头。final_prompt 对应预测第一个 token 的位置，尚未专门区分“明”和“红”。因此每个提示再独立追加 token “小”，提取这个新位置的注意力和输出分布。NPZ 内的 after_xiao_attention 形状为 [24,14,N+1]，最后一列为“小”自身。choice_probs 依次为 p_first_xiao、p_next_ming、p_next_hong，后两项的分母来自同一个新位置。

在 decision_probe.csv 中，two_token_total 为“明”和“红”的全词表概率和。这个总量很小时，二者内占比易误导。starts_with_xiao 为 0 表示实际回答未以“小”开头，此时尤其不能把固定前缀分支当作实际回答过程。其余权重列是固定前缀诊断中各层、各头的平均注意力。pairs.csv 中 probe_ming_share_1_minus_2 是两条件的“明”占比之差，方向为条件 1 减去条件 2。这个诊断不会改写模型原始回答或正确率。
