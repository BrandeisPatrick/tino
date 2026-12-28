# Tino：如何训练小型决策模型

**决策模型**读取一段情境和若干带类型的问题，一次前向计算就给出每个选项的概率。它不生成文字，因此无需解析输出。

**在找已发布的模型？** 快速上手、在 Mac 上训练、结果和引用方式都在 [docs/RELEASED_MODELS_zh.md](docs/RELEASED_MODELS_zh.md)。权重在 [Hugging Face](https://huggingface.co/BrandeisPatrick)。

[English](README.md) | 中文

## 研究问题

哪种方法能得到更好的小型决策模型：把普通大语言模型（解码器）改造成决策模型，还是直接训练编码器？我们又能把它做到多好？完整目标见 [plan/GOAL.md](plan/GOAL.md)。

## 现状

**计划已写好，但还没有开始执行。** 项目负责人 Patrick Li 于 2026 年 12 月 28 日暂时批准了计划，之后还会再审一次。审阅者提出了[十二处修改](plan/proposals.md)，目前均未生效。

在此计划之前已完成：107 次有记录的运行（包括失败的），以及五个已发布的模型。结论见 [RESEARCH.md](RESEARCH.md) 和 [LESSONS.md](LESSONS.md)。最新状态始终以 [HANDOFF.md](HANDOFF.md) 为准。

## 计划概要

- **公平比较：** 同一系列（Ettin，400M）的编码器和解码器，使用相同的数据和相同的训练选项。
- **另加一个更强的解码器：** Qwen3-0.6B。它预训练时读过更多文本，因此不用来判定胜负。
- **三项评分：** 答对率、置信度是否可信，以及选项换序后答案是否不变。
- **然后是我们自己的配方：** 把胜出的做法组合起来，在一直锁定的测试集上只测一次。
- **共六步，** 每一步都要单独批准：搭建、试点、主实验、我们的配方、更大的模型、附加研究。

设置、数据和规则见 [plan/DESIGN.md](plan/DESIGN.md)。

## 检查点

九个可能改变或终止这篇论文的问题，都还没有开始。每一页的预测和通过标准都在运行之前写好。

1. [这个问题是否仍无人回答？](checkpoints/01-question-open.md)
2. [我们的测试能否区分好模型和差模型？](checkpoints/02-test-sharp.md)
3. [比较是否公平？](checkpoints/03-race-fair.md)
4. [随机波动是否小到能看出胜者？](checkpoints/04-luck-small.md)
5. [哪条路线胜出？](checkpoints/05-route.md)
6. [胜者是否一直是胜者？](checkpoints/06-winner-holds.md)
7. [我们的配方能否胜过普通配方？](checkpoints/07-our-recipe.md)
8. [结论能推广多远？](checkpoints/08-carry.md)
9. [外人能否得出同样的结论？](checkpoints/09-stranger.md)

## 如何继续

1. 阅读 [HANDOFF.md](HANDOFF.md)：目前进展、下一步，以及哪些事不能开始。
2. 阅读 [AGENTS.md](AGENTS.md)：适用于人和 AI 代理的规则。
3. 阅读 [plan/GOAL.md](plan/GOAL.md) 和下一个检查点的页面。
4. 每次提交前运行 `python3 scripts/check_repo.py`。它会标出被改动的锁定页面、被改动的日志和失效的链接。

## 目录结构

| 路径 | 内容 |
|---|---|
| [HANDOFF.md](HANDOFF.md)、[AGENTS.md](AGENTS.md) | 当前状态；规则 |
| [plan/](plan/GOAL.md) | [目标](plan/GOAL.md)、[设计](plan/DESIGN.md)、[数据来源](plan/sources.json)、[修改提议](plan/proposals.md)、锁定记录和[旧版本](plan/old/README.md) |
| [checkpoints/](checkpoints/README.md) | 每个问题一页 |
| [log/](log/README.md) | [日志](log/journal.md)、[运行](log/runs.md)、[决定](log/decisions.md)；只增不改 |
| [work/](work/README.md) | 代码和数据：在哪里、如何运行和搭建 |
| [paper/](paper/README.md) | 文稿和图 |
| [.claude/skills/research/](.claude/skills/research/SKILL.md) | 本项目遵循的研究技能 |
| [docs/](docs/TRACKING.md) | 已发布的模型、早期阶段、文献证据，以及所有文件的索引 |
| `tino/`、`scripts/`、`configs/`、[`runs/`](runs/INDEX.md)、`images/` | 代码库、脚本、配方、所有已完成的运行和图片 |

许可证：[Apache-2.0](LICENSE)。
