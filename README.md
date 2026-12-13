# seer_battle —— 赛尔号怀旧服 6v6 对战引擎与策略 AI

内置完整的赛尔号怀旧服 6v6 对战规则引擎、AlphaZero 风格策略-价值 MCTS（`DUCT-600`）与不完全信息信念追踪，并提供**开箱即用的网页版人机对弈界面**和每回合实时 AI 战术建议。

- **零重型依赖**：除 Python 标准库外**仅依赖 `numpy`**，无需 PyTorch、Node.js 或独立数据库。
- **开箱即玩最强模型**：仓库已随附训练完成的实体注意力三头冠军模型 [data/models/value.npz](data/models/value.npz)（`entity_v8`，约 377 KB，同时输出局面估值、出招策略与替补策略三头）及备用策略网络 [data/models/policy_v2.npz](data/models/policy_v2.npz)（约 133 KB），克隆后即可直接对战。

---

## 快速开始（3 步开玩）

环境要求：**Python 3.9+**（Windows / macOS / Linux 均可）

### 1. 克隆仓库

```bash
git clone https://github.com/xuruiyu7/seer_battle.git
cd seer_battle
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 启动网页人机对弈

```bash
python -m seer.play.server --port 8765 --open
```

启动后会自动在浏览器打开 `http://127.0.0.1:8765`（未加 `--open` 时可手动访问该地址）。

> 如需同一局域网下的其他设备（如手机、另一台电脑）访问，可指定 `--host 0.0.0.0`：
> ```bash
> python -m seer.play.server --host 0.0.0.0 --port 8765
> ```

---

## 网页对弈功能说明

- **AI 强度档位**（默认开启最强档 `belief_mcts`）：
  - `策略价值 MCTS · 不开图（最强，DUCT-600）`：在 3 个不完全信息信念世界中各进行 600 次 Open-Loop MCTS 推演；
  - 也支持 `belief2n`、`belief2`、开图对照档位及基础基线 AI。
- **自由组队 & 预设队伍**：
  - 内置 49 只自建精灵配置（`data/pets/`）+ 100 套常见环境配置（`data/meta/pets/`）+ 6 支预设实战队（[data/teams_custom.json](data/teams_custom.json)，含自爆推队流、P6 均衡队等）及示例队 `sample_a`–`sample_g`；
  - 点击页面右上角「组阵容」可自由挑选 6 只精灵、调整首发顺位并按赛季积分规则保存为自定义队伍。
- **实时战争迷雾 & AI 建议面板**：
  - 严格对齐真实对战信息隐藏：对手血条仅显示百分比、未登场精灵隐藏；
  - 右侧面板展示 AI 本回合出招分布，以及站在你的真实视角下计算的 **AI 建议（`DUCT-600` 推荐比例、访问加权期望胜率、对手预判与逐条文字战术解释）**。
- **自动保存复盘**：每局打完会自动保存至 `data/records/human/`（已加入 `.gitignore`，不会污染代码仓库）。

---

## 项目目录

| 路径 | 说明 |
| :--- | :--- |
| `seer/engine` | 精灵属性、伤害公式、能力等级、异常状态、特性与私服 buff |
| `seer/sim` | 6v6 对战循环 `Battle`（换人、替补阶段、快速克隆、必中/先制/会心等规则） |
| `seer/belief` | 不完全信息信念追踪（推断对手未明牌精灵与努力值配置） |
| `seer/solve` | Open-Loop `DUCT-600` MCTS、矩阵博弈纳什求解器与 CFR |
| `seer/learn` | 自博弈数据生成、特征工程（v1–v6e）、纯 numpy 神经网络与实体注意力三头模型（`entity_v8`）迭代 |
| `seer/arena` | Bot 接口与配对评测场 |
| `seer/team` | PSRO 阵容与首发优化（P6） |
| `seer/play` | HTTP 服务与单文件网页前端（人机对弈 + 组队 + 实时 AI 建议） |
| `seer/replay` | 实战对战记录格式与引擎校验器 |
| `reference/` | 伤害公式参考实现与黄金测试 |
| `data/` | 精灵/环境配置、技能库、对位表、预设/多流派阵容库（`teams_league.json`）与冠军模型权重 |
| `tools/` | BWIKI 数据抓取/校验/审计、数据库构建与速度基准测试 |
| `docs/` | 规划进展、机制核对清单、记录指南与历史笔记 |

---

## 测试与进阶命令

### 运行全量单元测试

```bash
# 核心引擎、AI 搜索与对弈服务测试
python -m unittest discover -s seer -t . -p "test_*.py"

# 数据校验与工具测试
python -m unittest discover -s tools -t . -p "test_*.py"

# 伤害公式黄金测试
python reference/test_damage_model.py
```

### 竞技场评测 / 回放校验 / 性能基准

```bash
# 评测不同 Bot 对战表现
python -m seer.arena.arena --bots random greedy rule search1 --pairs 20

# 校验对战记录是否与引擎一致
python -m seer.replay.validate data/records/example.txt

# 引擎推演速度基准
python tools/bench_engine.py
```

---

## 相关文档

- 规划与迭代进展：[docs/PLAN.md](docs/PLAN.md)
- 怀旧服对战机制核对清单：[docs/mechanics_checklist.md](docs/mechanics_checklist.md)
- 实战记录与校验指南：[docs/recording_guide.md](docs/recording_guide.md)
- 历史开发笔记归档：[docs/legacy/](docs/legacy/)

---

## 致谢

本项目的机制对齐、精灵数据库与主流对手池建设离不开以下社区资料与开源项目的支持：

- **BWIKI 赛尔号维基**（<https://wiki.biligame.com/seer/>）：提供全量精灵种族值、技能参数（威力、先制、必中、效果文本）及可学技能数据；
- **B 站视频《【赛尔号XIn计划】PVP精灵性格学习力整理》**（[BV1Cy4c6LETV](https://www.bilibili.com/video/BV1Cy4c6LETV/)）：整理自视频的 100 套常见 PVP 精灵性格、学习力与配招方案，构成了 `data/meta/pets/` 环境池与信念先验基础；
- **4399 赛尔号攻略站与社区维基**：提供双属性克制「拆分求和再除」规则（[攻略原文](https://news.4399.com/gonglue/seer/jingyanxinde/825548.html)）、特性效果表（[4399 特性表](https://news.4399.com/seer/txxg/) / [精灵图鉴·特性](https://wiki.len-chat.ca/index.php?title=%E7%89%B9%E6%80%A7)）及怀旧服 S8 自定义 Buff 对战细节；
- **开源项目与算法参考**：[deepdiver-997/simulation-battle-system](https://github.com/deepdiver-997/simulation-battle-system)（Apache-2.0，机制对照参考）、中文社区先例 [AlphaSeer](https://www.bilibili.com/opus/837388725996486657)，以及 AlphaZero、Open-Loop DUCT-MCTS 与 PSRO 等博弈搜索研究工作。

## License

本项目采用 [MIT License](LICENSE) 开源。
