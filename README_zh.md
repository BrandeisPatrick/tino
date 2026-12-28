<div align="center">

![tino：在 Mac mini 上训练你自己的决策模型](./images/banner-zh.svg)

</div>

<div align="center">

[![GitHub Repo stars](https://img.shields.io/github/stars/BrandeisPatrick/tino?style=social)](https://github.com/BrandeisPatrick/tino/stargazers)
[![GitHub Code License](https://img.shields.io/github/license/BrandeisPatrick/tino)](LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/BrandeisPatrick/tino)](https://github.com/BrandeisPatrick/tino/commits/main)
[![GitHub pull request](https://img.shields.io/badge/PRs-welcome-blue)](https://github.com/BrandeisPatrick/tino/pulls)
[![Models](https://img.shields.io/badge/🤗-tino%20models-blue)](https://huggingface.co/BrandeisPatrick)

</div>

<div align="center">
  <h3>「只决策，不生成」</h3>
</div>

<div align="center">

[English](./README.md) | 中文

</div>

* tino 只用一台 Mac、约 **3 小时**、**4 GB** 内存，就能训练出一个**决策模型**。产物是一个 **43 MB** 的适配器，回答一道题只需 **50 到 85 ms**，不需要云端 GPU。
* 决策模型接收一个状态和若干带类型的问题（选择、打分、是非），一次前向计算就为每个选项给出校准后的概率。它不生成文本，所以输出无需解析。
* 完整流程都在这里：带校验和的数据加载、LoRA 与全量微调、从更大的 LLM 蒸馏、校准、评估，以及一个让 Mac 在训练时照常可用的内存守卫。核心库是基于 [MLX](https://github.com/ml-explore/mlx) 的约 1,000 行 Python。
* 五个训练好的模型和教师模型标签已在 Hugging Face 公开。文中数字背后的全部 86 次运行都记录在本仓库，包括失败的那些。
* tino 也是一份研究记录：四个研究问题、训练前写下的假设、配对显著性检验，以及九条经验。

> 注：文中所有数字均在 16 GB 统一内存的 Apple M4 上测得，也就是基础款 Mac mini 的芯片和内存。“3 小时”指 `tino-adapter` 方案在 Qwen3-0.6B 上训练两个 epoch 的耗时。每题耗时来自批量评估：新来源测试集上为 52 ms，题目更长的训练来源上为 85 ms。

---

<div align="center">

![决策模型的工作原理](./images/how-it-works.svg)

</div>

---

# 📌 项目介绍

很多大语言模型调用其实是在做决策：这张工单转给谁、这笔退款批不批、这条消息要不要标记。聊天模型的做法是写一段文字，再由你去解析。决策模型直接读入选项、返回各自的概率，速度更快，还给你一个可以设阈值的数字。

tino 以小型开源解码器 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-Base) 为基础，沿用 [Jev](https://openrouter.ai/blog/insights/what-is-jev/) 及其开源复现 [Kev](https://github.com/jaredpalmer/kev) 的设计来构建决策模型，再研究在 16 GB 的 Mac 上哪种训练方式效果最好。

#### 🎉 本项目包含以下内容

- 核心库 [`tino/`](tino/)：输入格式、模型与指针头、数据加载、评估指标、蒸馏损失、内存守卫和推理 API。
- [`configs/`](configs/) 中的三套方案：LoRA 适配器、全量微调、从 LLM 教师模型蒸馏。
- 同一模型的生成式版本，直接写出答案（[`scripts/train_gen.py`](scripts/train_gen.py)），用来对比“决策”与“生成”。
- 为单台 16 GB 机器设计的任务队列和内存守卫。
- 每次运行的配置、日志和结果，见 [`runs/`](runs/INDEX.md)；训练出的模型还附有逐题预测。
- 文档：[RESEARCH.md](RESEARCH.md)、[LESSONS.md](LESSONS.md) 和[文章草稿](paper/article.md)。

#### 📝 更新日志

<details>
<summary> <b>2026-12-02</b> </summary>

- 五个模型和教师模型标签已在 Hugging Face 公开。
- 采用 Apache-2.0 协议，新增中英文 README。

</details>

<details>
<summary> <b>2026-11-05</b> </summary>

- Phase 2 完成：第三个随机种子、1.7B 模型、1.7B 和 8B 教师模型。
- 0.6B 和 1.7B 的生成式对照版本。

</details>

<details>
<summary> <b>2026-10-28</b> </summary>

- 仓库公开，发布含九张图的文章草稿。
- 五个模型训练于 10 月 22 日至 25 日，并总结出九条经验。

</details>

#### 🎉 已发布模型列表

| 模型 | 方案 | 文件 | 训练来源 | 新来源 |
|---|---|---|---|---|
| [`tino-distil`](https://huggingface.co/BrandeisPatrick/tino-distil) ⭐ | LoRA，损失一半来自真实标签、一半来自 Qwen3-4B 教师模型 | 43 MB | 0.808 | 0.636 |
| [`tino-adapter`](https://huggingface.co/BrandeisPatrick/tino-adapter) | LoRA，真实标签 | 43 MB | 0.810 | 0.613 |
| [`tino-finetuned`](https://huggingface.co/BrandeisPatrick/tino-finetuned) | 全量微调 | 2.1 GB | 0.810 | 0.618 |
| [`tino-adapter-post`](https://huggingface.co/BrandeisPatrick/tino-adapter-post) | LoRA，基于后训练版 Qwen3-0.6B | 43 MB | 0.810 | 0.615 |
| [`tino-distil-a1`](https://huggingface.co/BrandeisPatrick/tino-distil-a1) | LoRA，仅用教师模型标签 | 43 MB | 0.750 | 0.671 |

表中为已发布权重的测试集准确率（随机种子 0）。在新来源上，不同随机种子最多相差 5 个百分点，请结合“评估”一节的种子图来看这张表。作为参考，Kev-0.6B 在其模型卡上报告的数字是 0.808 和 0.642。⭐ 默认推荐 `tino-distil`：它的原始概率本身就是校准的。Hub 上的具体版本见 [docs/MODELS.md](docs/MODELS.md)。

# 📌 快速开始

<details>
<summary>使用的软硬件环境（仅供参考）</summary>

* Apple M4，16 GB 统一内存。训练需要 Apple 芯片的 Mac。
* macOS 27
* Python 3.12，[uv](https://docs.astral.sh/uv/)
* mlx 0.32.3，mlx-lm 0.32.0

</details>

## 第 0 步

```bash
git clone https://github.com/BrandeisPatrick/tino && cd tino
uv sync
```

## Ⅰ 🚀 使用已发布模型

```python
from tino.api import Decider

d = Decider.load("BrandeisPatrick/tino-distil")
print(d.decide({
    "state": "Customer message: I was charged twice for the same order. "
             "Please reverse one of the charges today.",
    "questions": {
        "topic": {"type": "choice", "instructions": "What is this message about?",
                  "criteria": {"billing": None, "shipping": None, "account": None, "technical": None}},
        "urgent": {"type": "noul", "instructions": "Does the customer ask for action today?"},
        "mood": {"type": "score", "instructions": "How satisfied is the customer?",
                 "criteria": ["very dissatisfied", "dissatisfied", "neutral", "satisfied", "very satisfied"]},
    },
}))
```

保存为 `demo.py`，运行 `uv run python demo.py`。首次调用会下载基础模型（1.2 GB）和适配器（约 50 MB）。实际输出如下（已重新排版）：

```python
{'answers': {
    'topic': {'type': 'choice', 'choice': 'billing', 'confidence': 0.5829,
              'probabilities': {'billing': 0.6871, 'shipping': 0.0601, 'account': 0.0491, 'technical': 0.2036}},
    'urgent': {'type': 'noul', 'noul': 0.9503},
    'mood': {'type': 'score', 'score': 1.1692, 'confidence': 0.4563,
             'legend': {'0': 'very dissatisfied', '1': 'dissatisfied', '2': 'neutral',
                        '3': 'satisfied', '4': 'very satisfied'},
             'probabilities': {'0': 0.2416, '1': 0.4865, '2': 0.1742, '3': 0.0566, '4': 0.0412}}},
 'state_truncated': False}
```

| 问题类型 | 你提供 | 你得到 |
|---|---|---|
| `choice` | 带名称的选项，每个可附一段描述 | 最可能的选项、每个选项的概率、置信度 |
| `noul`（Jev 对是非题的叫法） | 一个是非题 | 回答“是”的概率 |
| `score` | 一组有序的等级 | 期望等级、每个等级的概率、置信度 |

## Ⅱ 🛠️ 训练你自己的模型

### 1' 冒烟测试

```bash
uv run python scripts/train.py --config configs/tino-adapter.json --smoke --no-sync
```

用 240 道题跑通整个流程，约十分钟。数据和基础模型在首次使用时下载。

### 2' 开始训练

```bash
caffeinate -i nice -n 10 uv run python scripts/train.py --config configs/tino-adapter.json --no-sync
```

| 方案 | 配置 | 耗时 | 峰值内存 | 文件 |
|---|---|---|---|---|
| LoRA 适配器，真实标签 | `configs/tino-adapter.json` | 3.2 h | 4.05 GB | 43 MB |
| 蒸馏适配器 ⭐ | `configs/tino-distil.json` | 3.3 h | 4.04 GB | 43 MB |
| 全量微调 | `configs/tino-finetuned.json` | 3.0 h | 6.90 GB | 2.1 GB |

耗时和内存均为各自三个随机种子的平均值。

<details>
<summary>说明：记录同步、参数覆盖、1.7B 模型</summary>

* 不加 `--no-sync` 时，每次训练都会把记录提交到 `runs/` 下，并在每次评估时推送。本仓库就是这样跟踪自己的训练的；在你自己的克隆里，请保留这个参数。
* 代码有未提交的改动时，训练会拒绝启动，这样每次训练都能追溯到某个提交。`--allow-dirty` 可跳过这项检查。
* 任何顶层配置项都能覆盖：`--set seed=1 epochs=1`。嵌套的值用 JSON 写。
* 同一方案在 Qwen3-1.7B 上耗时 5.9 小时，占用 4.90 GB：

```bash
uv run python scripts/train.py --config configs/tino-adapter.json --no-sync --set name=tino-adapter-1.7b \
  base_model=Qwen/Qwen3-1.7B-Base base_revision=ea980cb0a6c2ae4b936e82123acc929f1cec04c1 \
  dtype=bfloat16 eval_token_budget=2048
```

* 要跑多个任务，把命令逐行写入 `queue/pending.txt`，再运行 `caffeinate -i nice -n 10 bash scripts/queue_run.sh`。同一时间只运行一个任务。

</details>

### 3' 使用你的模型

```python
d = Decider.load("checkpoints/<run-id>/publish")
```

# 📌 数据介绍

训练和评估使用 [`jaredpalmer/kev-suites`](https://huggingface.co/datasets/jaredpalmer/kev-suites)，固定在同一个版本。加载时，每个文件都会对照清单中的校验和进行核验。

| 数据集 | 内容 | 题目数 |
|---|---|---|
| `decision-v7` | 十个公开数据集，以及生成的政策与规则记录（“训练来源”） | 训练集 15,576，开发集 1,468，校准集 1,148，测试集 1,440 |
| `transfer-v4` | 从未参与训练的来源（“新来源”） | 开发集 764，测试集 764 |
| `transfer-v9` | `transfer-v4` 加上 MMLU-Pro、证据深埋的记录和无从判断的记录（“最难”） | 测试集 1,264 |

一条记录由一个状态和它的问题组成：

```json
{"state": "Order placed 9 days ago, delivered 2 days later. Returns accepted within 14 days of delivery.",
 "questions": {"returnable": {"type": "noul", "instructions": "Can this order still be returned?", "label": true}}}
```

<details>
<summary>教师模型标签与自定义数据</summary>

* **教师模型标签。** 蒸馏读取的是 [`BrandeisPatrick/tino-teacher-labels`](https://huggingface.co/datasets/BrandeisPatrick/tino-teacher-labels)：4-bit 的 Qwen3 教师模型（1.7B、4B、8B）对各选项给出的对数概率。选项超过 26 个的题目没有教师标签，仍用真实标签：15,576 道训练题中有 1,000 道。要换用别的教师模型打标签，复制 `configs/teacher-qwen3-4b.json`，把 `labels_repo` 指向你自己 Hugging Face 账号下的数据集，然后运行 `scripts/label_teacher.py`。之后在蒸馏配置里填好 `labels_repo` 和 `labels_revision`。
* **自定义数据。** [`tino/data.py`](tino/data.py) 中的加载器只读取 `kev-suites`。要用自己的题目训练，需要在这里做一处小改动，让它读取按上面记录格式写成的 JSONL 文件。内置选项还没有写。

</details>

# 📌 模型

主干网络对每道题读入一行：

```text
<STATE> state  <Q> question  (<OPT> option </OPT>) × K  <DECIDE>
```

指针头拿每个 `</OPT>` 处的隐藏状态与 `<DECIDE>` 处的隐藏状态打分。对这 K 个分数做 softmax 就得到概率，因此模型能处理任意数量的选项。分隔符复用了 Qwen 中很少用到的特殊 token，不需要新增嵌入行。在校准集上拟合的温度用来修正剩余的校准偏差。

| | tino 0.6B | tino 1.7B |
|---|---|---|
| 基础模型 | `Qwen/Qwen3-0.6B-Base` | `Qwen/Qwen3-1.7B-Base` |
| 层数、隐藏维度 | 28, 1,024 | 28, 2,048 |
| 可训练参数，LoRA rank 16 加指针头 | 10.6M | 18.5M |
| 可训练参数，全量微调 | 441M | 未运行 |
| 指针头宽度 | 256 | 256 |

# 📌 实验

## Ⅰ 训练开销

![各方案的训练开销](./images/cost.svg)

每套方案都能在 16 GB 内跑完，还绰绰有余。适配器自身的 MLX 内存峰值是 4 GB。

## Ⅱ 一次训练

![一次训练中的损失、开发集准确率和空闲内存](./images/training.svg)

两个 epoch 共 2,881 步。这次训练中空闲内存从未低于 58%。其他应用可能把它压得更低，内存守卫就是为此而设。

<details>
<summary>方案细节</summary>

| | |
|---|---|
| 适配器 | LoRA rank 16，scale 2.0，dropout 0.05，作用于每一层全部七个注意力和 MLP 投影 |
| 优化器 | AdamW，峰值学习率 1e-4（LoRA）和 2e-4（指针头），5% 预热，余弦衰减到 10% |
| 批次 | 按长度分组，每步最多 2,048 个填充后的 token |
| 模型选择 | 取开发集准确率最高的检查点，每个 epoch 检查四次 |
| 蒸馏 | loss = α · KL(teacher ‖ student) + (1 − α) · 真实标签上的交叉熵，α = 0.5 |
| 全量微调 | 用 Adafactor 训练全部 transformer 层，冻结词嵌入 |

</details>

# 📌 评估

## Ⅰ 准确率

![各方案的测试集准确率，每个点代表一个随机种子](./images/accuracy.svg)

* 在训练来源上，全量微调、适配器和半教师适配器都在 0.81 左右。
* 在新来源上，同一方案换个随机种子最多相差 5 个百分点，比任何两种 0.6B 方案之间的差距都大。
* 模型规模在每个测试集上都有帮助：1.7B 适配器都比 0.6B 高出 3 到 4 个百分点。

## Ⅱ 校准

<div align="center">
<img src="./images/calibration.svg" alt="可靠性图：蒸馏模型与真实标签适配器对比" width="460">
</div>

只用真实标签训练的模型会过度自信。把一半训练目标换成教师模型的概率，就能在域内准确率不变的前提下解决这个问题：新来源上的原始校准误差从 0.128 降到 0.045。

## Ⅲ 直接决策 vs. 生成答案

![决策模型与生成式模型的准确率与每题耗时（秒）](./images/speed.svg)

用相同的主干、数据和适配器，还训练了一个写出答案的版本。在 0.6B 规模下，一次前向计算直接决策，准确率高 2.0 个百分点，速度是生成式的 3.4 倍。在 1.7B 规模下，生成式的两个随机种子中有一个训练发散，决策式的三个都没有。

## Ⅳ 九条经验

1. 全量微调和适配器的准确率相同，按成本选。
2. 随机种子对准确率的影响，大于训练方法。
3. 遇到陌生的题目，上限由模型规模决定，而不是训练方案。
4. 蒸馏传递的是校准，不是知识。
5. 教师模型的权重越大，域内准确率越低，换来一点迁移能力。
6. 只有 4,000 道题时，21 次 LoRA 训练中有 6 次失败。失败很容易看出来：对数损失停在瞎猜的水平上。
7. 先推理再回答能多拿 3 到 4 个百分点，但耗时约为 100 倍。
8. 所有模型在 `score` 题上都弱。
9. 在 16 GB 上，决定能跑什么的是内存 bug，而不是超参数。

每条经验及其背后的表格见 [LESSONS.md](LESSONS.md)。研究问题和显著性检验见 [RESEARCH.md](RESEARCH.md)。

# 📌 其他

## 🛡️ 机器安全

[`tino/guard.py`](tino/guard.py) 在每一步之前检查内存，并把 MLX 的内存上限设为 10 GB。空闲内存低于 25% 时暂停训练。空闲内存低于 12%、swap 增长达到 6 GB，或暂停超过 30 分钟时，它会干净地停止训练，并保留最佳检查点。

## 🗂️ 仓库结构

<details>
<summary>各类内容的位置</summary>

| 路径 | 内容 |
|---|---|
| [HANDOFF.md](HANDOFF.md) | 新读者从这里开始：项目现状、下一步和未决事项。规则见 [AGENTS.md](AGENTS.md) |
| [plan/](plan/goal.md)、[checkpoints/](checkpoints/README.md) | 当前目标与设计，以及按顺序排列的研究问题 |
| [RESEARCH.md](RESEARCH.md) | 研究问题、实验规程、每个实验及其结论 |
| [LESSONS.md](LESSONS.md) | 九条经验，各附一张表 |
| [docs/PHASE2.md](docs/PHASE2.md) | Phase 2 计划，以及训练前写下的假设 |
| [paper/article.md](paper/article.md) | 文章草稿及其图表 |
| [log/](log/README.md) | 日志（每个工作日一条记录）和决策记录 |
| [runs/INDEX.md](runs/INDEX.md) | 每次运行：类型、结束方式、关键数字、权重存放位置 |
| [docs/MODELS.md](docs/MODELS.md) | 已发布的模型和数据集，附 Hub 版本 |
| [docs/TRACKING.md](docs/TRACKING.md) | 仓库如何组织，以及如何新增实验 |
| [docs/ENGINEERING.md](docs/ENGINEERING.md) | 出过的问题：症状、修复和对应提交 |
| [images/](images/) | 本页的图，由 `scripts/readme_figures.py` 根据训练记录重新生成 |
| `configs/`, `scripts/`, `tino/` | 训练方案、训练与评估脚本，以及核心库 |

</details>

## ⚠️ 局限

* 这些都是 0.6B 模型。遇到和训练数据差异大的题目，准确率远低于训练来源。
* 它们不会做日期运算。问一个 40 天前下的订单是否仍在 14 天退货期内，`tino-distil` 以 0.87 的概率回答“是”。在留出的 40 道截止期限题上，它每次都选三个等级中间的那个，准确率只有 0.25。
* `score` 题的等级完全命中率，在训练来源上约为 50%，在新来源上更低。
* 训练数据是英文的。
* 1.7B 权重还没有上传到 Hub。

# 📌 致谢

* [Kev](https://github.com/jaredpalmer/kev)（Apache-2.0）：输入布局、分隔符 token、渲染规则和指针头（本项目用 MLX 重新实现），以及 `kev-suites` 数据。
* TypeSafe 的 [Jev](https://openrouter.ai/blog/insights/what-is-jev/)：决策模型的思路和答案格式。
* [Qwen3](https://github.com/QwenLM/Qwen3)、[MLX](https://github.com/ml-explore/mlx) 和 [mlx-lm](https://github.com/ml-explore/mlx-lm)。
* [MiniMind](https://github.com/jingyaogong/minimind)：本页的版式。

# 🎓 引用

```bibtex
@misc{li2026tino,
  title        = {Small decoders as decision models: full fine-tuning, adapters and
                  distillation from an autoregressive teacher on a 16 GB laptop},
  author       = {Li, Patrick},
  year         = {2026},
  month        = oct,
  howpublished = {\url{https://github.com/BrandeisPatrick/tino}},
  note         = {Draft v0.1}
}
```

# ⚖️ 开源协议

本仓库采用 [Apache-2.0 License](LICENSE) 开源。
