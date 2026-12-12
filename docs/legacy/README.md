# 赛尔号 6v6 策略 AI · 计划包 v1.3

本目录是《赛尔号（怀旧服）6v6 策略 AI 完整训练计划》的配套材料。主文档约 3.6 万字，覆盖规则校准、1v1 精确解、6v6 自对弈、对手配置推断、阵容元博弈和部署。

**v1.1**：补充客户端内置计算器的校准方法；明确伤害公式的“42 vs 40 / floor vs round”两个版本；加入业余 36-40 周排期；把环境接入 A/B/C 展开成对比表；记录本机 `SeerGame.exe` / `SeerTool` / `core.swf` 的可用线索。

**v1.2**：确认接入用 C（人工执行）、目标打路人；用客户端计算器截图锁定“PC 公式 + 全局 ×2”（217..256 / 326..384 完全吻合）；伤害模型新增 `global_multiplier`，测试增至 24 条；开始整理 `D:\GGGGGGGGame\seer_ai\pets` 的 49 张精灵截图和私有服自定义 buff。

**v1.3**：精灵数据 **49/49 全部转写完成**，格式升到 v2（同序号多只、性别、双属性复合图标、反推种族值）；新增 `tools/calibrate_stats.py`，用 294 个实测点校准能力值公式，**发现学习力不能先 `//4`**（exact-EV 289/294 vs 249/294），并纠正“顽皮”= +防御/-特攻、验证了等级项（99 级样本）。

## 文件

| 文件 | 说明 |
|---|---|
| [赛尔号6v6策略AI训练计划.md](赛尔号6v6策略AI训练计划.md) | 主文档：目标、形式化、P0-P6 路线、模型配方、信念推断、PSRO、评估、风险、数据清单 |
| [assets/architecture.png](assets/architecture.png) | 系统分层图（规则 → 概率 → 决策 → 元博弈 → 部署） |
| [assets/roadmap.png](assets/roadmap.png) | 20 周压缩版路线图（业余按 36-40 周排） |
| [reference/damage_model.py](reference/damage_model.py) | 伤害/能力值参考实现：39 档随机数 + 会心分支，精确概率分布 |
| [reference/test_damage_model.py](reference/test_damage_model.py) | 34 条黄金测试（官方伤害公式、exact-EV、99 级样本、roll 回放） |
| [reference/schema_example.yaml](reference/schema_example.yaml) | 数据包格式示例（精灵/技能/克制/性格/配置/队伍） |
| [reference/make_figures.py](reference/make_figures.py) | 重新生成两张示意图（Pillow） |
| [tools/calibrate_stats.py](tools/calibrate_stats.py) | 反推测种族值 + 对比 exact-EV / floor-EV 两版能力值公式 |
| [tools/validate_data.py](tools/validate_data.py) | 校验 pets / custom_buffs：必填字段、`id+build` 唯一、EV≤510、4 技能、buff id 唯一 |
| [tools/build_dataset.py](tools/build_dataset.py) | 打包成 [data/build/dataset.json](data/build/dataset.json)：版本、每文件 sha256、整体 digest、`--check` 过期检测 |
| [tools/wiki_parse.py](tools/wiki_parse.py) | 解析 BWIKI 的 wikitext（走 `api.php`，不截断）：种族值、技能类别/威力/命中/先制/效果 |
| [tools/bwiki_fetch.py](tools/bwiki_fetch.py) | 按精灵序号批量抓 BWIKI 精灵+技能，输出 YAML 行；`--cache/--from-cache` 可离线 |
| [tools/duel_report.py](tools/duel_report.py) | 1v1 对局报告：按序号加载、可选额外配招、跑 N 局输出胜率 |
| [tools/team_round_robin.py](tools/team_round_robin.py) | 6v6 队伍循环赛（贪心策略、双向对比、输出矩阵与排名） |
| [tools/team_optimizer.py](tools/team_optimizer.py) | 6v6 队伍贪心优化（从 1v1 排名前列挑 6 只，对样本队爬山替换） |
| [tools/team_nash.py](tools/team_nash.py) | 队伍池零和均衡（7×7 胜率矩阵 + 混合策略） |
| [tools/policy_round_robin.py](tools/policy_round_robin.py) | 指定策略（贪心/1 层前瞻/2 层搜索/均衡开局）的 1v1 循环赛与排名 |
| [tools/per_matchup_mdp.py](tools/per_matchup_mdp.py) | 单对局 MDP：按血量/强化分桶学首回合最优动作 |
| [tools/validate_mdp_table.py](tools/validate_mdp_table.py) | 对 MDP 开局表逐对做 A/B 校验，输出权威建议表 |
| [tools/t1_equilibrium.py](tools/t1_equilibrium.py) | 单对局首回合 4×4 矩阵 + 均衡解 + 实战校验 |
| [tools/t1_batch.py](tools/t1_batch.py) | 批量计算前 N 名两两的开局均衡（可选实战校验） |
| [tools/refresh_playbook_rates.py](tools/refresh_playbook_rates.py) | 用最新主榜刷新攻略表胜率列（不重跑 hybrid） |
| [tools/build_info_db.py](tools/build_info_db.py) | 生成精灵/技能/特性/Buff 信息库（SQLite + JSON） |
| [tools/bwiki_all_skills.py](tools/bwiki_all_skills.py) | 从 BWIKI 抓每只精灵的全部可学技能 |
| [tools/check_matrix.py](tools/check_matrix.py) | 校验攻略表/矩阵一致性（对数、对称、取值域） |
| [tools/mark_uncertain.py](tools/mark_uncertain.py) | 给攻略表标记“样本不足（CI 过宽）”的行 |
| [tools/t1_distribution.py](tools/t1_distribution.py) | 伤害分布版首回合矩阵（枚举 39×39 roll，不用期望伤害） |
| [tools/exact_pair.py](tools/exact_pair.py) | 单对局精确解：V/均衡混合 + 对 hybrid 实战 |
| [docs/exact_duel.md](docs/exact_duel.md) | 单对局精算：精确状态、伤害分布、矩阵博弈与进度 |
| [docs/dp_extension.md](docs/dp_extension.md) | 单对局 DP 的通用化设计：技能角色、状态 schema、第二对配置 |
| [data/build/dp_matchups.md](data/build/dp_matchups.md) | DP 胜率表（均衡口径，目前 2 对）与扩展计划 |
| [tools/recheck_mdp_corrections.py](tools/recheck_mdp_corrections.py) | 对被 A/B 推翻的 MDP 推荐做 5000 局高样本复核 |
| [tools/audit_damage.py](tools/audit_damage.py) | 伤害保真度审计：engine 分布 vs reference 官方公式（随机抽样对照） |
| [docs/alphaSeer_review.md](docs/alphaSeer_review.md) | 参考项目 AlphaSeer（Gitee）的对比笔记：公式、状态/动作、奖励与可借鉴点 |
| [docs/matchups.md](docs/matchups.md) | 1v1 对局笔记（迪符特 vs 魔焰猩猩、丽莎布布 vs 猛虎王/迪符特）与通用结论 |
| [docs/rank_notes.md](docs/rank_notes.md) | 1v1 全量排名前 10、克制关系与策略敏感性说明 |
| [docs/abstraction_notes.md](docs/abstraction_notes.md) | 状态抽象实验记录与 CFR/搜索的状态规模方案 |
| [docs/environment_gaps.md](docs/environment_gaps.md) | 环境缺口清单（数据/规则/速度/观察层）与优先级 |
| [docs/calibration_notes.md](docs/calibration_notes.md) | 会心率/异常时长/双属性的校准记录与敏感性数据 |
| [docs/1v1_strategy.md](docs/1v1_strategy.md) | 当前 1v1 策略说明（greedy/lookahead/hybrid）、排名口径与两两胜率矩阵入口 |
| [docs/1v1_status.md](docs/1v1_status.md) | 1v1 当前状态总览：可用结论、文件地图、未解决问题 |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | 排名版本变更记录（v8→v18）与各版原因 |
| [docs/1v1_matchups.md](docs/1v1_matchups.md) | 每对精灵的对局攻略：推荐出招序列、斩杀回合、示例 |
| [docs/buffs_status.md](docs/buffs_status.md) | 精灵专属 buff 实装状态（已实装/缺口/对排名的影响） |
| [docs/learned_policy.md](docs/learned_policy.md) | 学习型 1v1 策略：Q 学习 / 价值回归 / rollout 监督的结果与局限 |
| [docs/opening_equilibrium.md](docs/opening_equilibrium.md) | 开局 4×4 均衡：每个对局首回合该怎么出（含强弱化比例） |
| [data/build/matchup_playbook.md](data/build/matchup_playbook.md) | 1128 对局攻略总表（hybrid 10 局/对，含双方前 3 回合出招） |
| [seer/engine/](seer/engine/) | 规则引擎：PetProfile、伤害分布（官方公式，无全局倍率）、本系/克制、buff hook、异常状态、能力等级（含命中特例）、技能效果解析（含 regen/寄生持续）、装备 schema 与挂载；55 条测试 |
| [seer/sim/](seer/sim/) | 模拟器：1v1 / 6v6 队伍、队伍文件加载、换人与自动替补（换人清零能力等级）、异常状态、能力等级、技能效果、合法动作（含 PP 耗尽兜底）、随机/贪心自对弈、决斗模拟（含命中折算、搜索与对手模型）、观察层（隐藏信息）+ 规则策略；73 条测试 |
| [data/status_rules.json](data/status_rules.json) | 9 种异常状态（控制类无法行动、中毒/烧伤/冻伤/寄生每回合 1/8、烧伤降攻 50%、睡眠被命中解除） |
| [data/teams/](data/teams/) | 6v6 队伍样本（`sample_a`–`sample_g`，含优化队 E/F/G，按序号引用 `data/pets`） |
| [data/equipment/](data/equipment/) | 装备/刻印/称号数据格式草案（数值待确认，暂未填数据） |
| [seer/solve/](seer/solve/) | 1v1 精确解：矩阵博弈（2×2 闭式 + 支撑枚举）+ 按 HP 反向归纳 + 全循环赛 + 状态博弈（`state_game.py`，支持 PP）+ CFR 最小实现；23 条测试 |
| [data/type_chart.json](data/type_chart.json) | 16 属性克制表（单属性倍率 + 双属性两种合成规则） |
| [data/pets/CALIBRATION.md](data/pets/CALIBRATION.md) | 能力值校准结论、逐项明细、待查项 |
| [data/pets/README.md](data/pets/README.md) | 截图转写格式 v2 与进度（6/49） |

## 快速开始

```bash
cd reference

# 伤害分布：威力 80 / 攻击 300 / 防御 200 / 2 倍克制 / 本系
python damage_model.py --power 80 --atk 300 --def 200 --type 2 --stab 1.5 --hp 300

# 运行单元测试
python -m unittest test_damage_model -v

# 重新生成图片
python make_figures.py
```

示例输出：

```
伤害范围: 262 .. 616
期望伤害: 302.76
分位数  : p10=267  p50=286  p90=307
斩杀概率: 23.0769%  (3/13)
```

这个例子说明：期望 302.76 看似稳定击杀 300 血，实际只有 23.08% 的斩杀概率；对 320 血仍有 6.25% 的会心斩杀。**不要用均值代替分布。**

## 当前状态

- ✅ 伤害/能力值公式：伤害按官方公式（无全局倍率、中间保留小数、最后 floor）实现，34 条测试；`calc_stat` 已按实测改为 exact-EV（`ev/4` 分数 + 末尾 floor）。
- ✅ 客户端计算器实测：PC 公式主体 + 全局 ×2 与截图完全一致（217..256 / 326..384）。
- ✅ 能力值公式校准：49 只精灵/个体、294 个观测点（含 1 只 99 级）；exact-EV 写法 289/294，`ev//4` 只有 249/294；未解释项 5 个（070 雷伊攻击/特攻、601/609/907 速度）。
- ✅ 精灵数据：49/49 全部入库（含 48 个物种、306 两只个体、多只双属性），种族值/属性/技能类别/命中/先制经 **BWIKI API 全量同步**（0 个缺类别、0 个缺命中、0 个 `type:"?"`），面板差额记入 `stat_bonus`。
- ✅ 数据校验：`tools/validate_data.py` 全量跑通，0 错误 / 12 警告；78 个技能类型 `"?"` 已单独计数待补。
- ✅ 引擎骨架：`seer/engine/` 可加载 49 只精灵、重算六项、按 buff 修正、算伤害分布（官方公式，无全局倍率）、本系/克制、状态与能力等级，55 条测试全绿。
- ✅ 模拟器：1v1 / 6v6 队伍、换人与倒下自动替补、9 种异常状态、能力等级（+6..-6）、技能效果、`legal_actions` + 随机自对弈（同 seed 复现）、决斗模拟（强化提速反超），79 条测试全绿。
- ✅ 1v1 精确解：`seer/solve/` 按 HP 反向归纳 + 每状态 2×2 矩阵博弈，30 条测试全绿；`tournament.py` 可跑全循环赛。**多策略平均**（贪心/lookahead/hybrid 各 10 局/对）下 48 只 100 级：**谱尼 73.7% 第一，萨格罗斯 72.5%、迪符特 71.5%、布莱克 66.9%（完整榜 `data/build/1v1_mix10_v21.md`，120 局/对；含 S8 加成与卡拉巨龙技能修正）。
- ⚠️ 规则校准：**尚未用真实对战日志验证**。取整顺序、暴击率、个体是否 1:1、性格修正顺序都需要 P0 阶段用实测数据锁定。
- 🔎 本机线索：`SeerGame.exe` 是 Electron + Flash，指向私有服务器；`SeerTool` 带 `bridge` 和 `core.swf`；客户端里有 `petCalcBtn` / `calcPetInfo` 的精灵计算器逻辑。
- ⬜ 模拟器、策略网络、信念滤波、阵容搜索、部署适配器：尚未实现；主文档给出了接口、算法、超参和验收门。

## 下一步

1. 补模拟器规则：道具/刻印/称号；技能命中率与类别数据继续进 YAML。
2. 用客户端精灵计算器做一组“学习力 252/253/254/255”对照，定位 601/609/907 的速度偏差。
3. 用图鉴核对 48 个物种的种族值、9 只双属性判定和剩余 `type:"?"` 技能（359 已按百科核对）。
4. 给 11 条 `needs_design` buff 补 `design_notes`。
5. 用实战日志校准异常状态持续回合与会心率。

## 依赖

`damage_model.py`、`test_damage_model.py`、`make_figures.py` 只用 Python 标准库 + Pillow（仅画图需要），没有 PyTorch/numpy 依赖。
`tools/calibrate_stats.py` 只用标准库（自带极简 YAML 读取，不依赖 PyYAML）。

## 快速复现（v18 全套）

```bash
cd seer-ai-plan

# 1) 主榜（48 只 × 60 局/对，约 20 分钟）
python tools/policy_round_robin.py --top 48 --games 20   --modes greedy,lookahead,hybrid   --out data/build/1v1_mix10_v18.json --markdown data/build/1v1_mix10_v18.md

# 2) 攻略总表 + 矩阵（hybrid 50 局/对，约 25 分钟；再导出矩阵秒级）
python tools/matchup_playbook.py --games 50 --input data/build/1v1_mix10_v18.json
python tools/export_matrix.py
python tools/check_matrix.py

# 3) 开局权威表（前 16 两两，约 40 分钟）
python tools/t1_batch.py --top 16 --games 20 --validate-games 100

# 4) 精英池细分榜（前 16 内部，约 4 分钟）
python tools/policy_round_robin.py --top 16 --games 40   --modes greedy,lookahead,hybrid   --out data/build/1v1_elite16.json --markdown data/build/1v1_elite16.md

# 5) 校验
python tools/validate_data.py
python tools/audit_damage.py
python tools/effect_audit.py
python -m unittest test_damage_model   # 需在 reference/ 下
```

## 阵容竞技场（Web）

`webapp/` 提供可自托管的阵容对战平台：自定义性格/学习力/四技能，提交 `auto` 或 `fixed` 策略，任意两套阵容对战并生成排行榜。

```bash
python webapp/server.py --port 8000   # 打开 http://127.0.0.1:8000
python webapp/tournament.py --seeds 3 # 循环赛积分榜
```

详见 [webapp/README.md](webapp/README.md)。示例榜单：`data/build/arena_standings.md`。
