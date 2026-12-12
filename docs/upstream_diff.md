# 与上游 C++ 引擎的逐项差异（simulation-battle-system）

来源：[deepdiver-997/simulation-battle-system](https://github.com/deepdiver-997/simulation-battle-system)（Apache-2.0）。
本次通过 GitHub API 读取（`git clone` 被网络重置，未整仓拉取）：
`include/numerical-calculation/calculation.h`、`include/effects/damage_pipeline.h`。

## 1. 基础伤害公式：一致

上游（calculation.h L78-85）：

```cpp
damage = (0.84 * Attack / Defense * power + 2) * restraint
       * (217 + sbs_rand() % 39) / 255;
if (involve(...)) damage *= 1.5;
return damage; // double -> int 截断
```

- `0.84 = 42/50` ⇔ 我们 `(等级×0.4+2)` 项：`42/50 = 0.84`；
- 随机 `217 + rand()%39` ⇔ 我们 `217..255` 均匀；
- 本系 ×1.5、最后一次取整 ⇔ 我们 `floor_mode="single"`；
- **结论：公式口径完全一致**，可互为佐证。

## 2. 克制与本系

| 机制 | 我们 | 上游 |
|---|---|---|
| 双属性防守 | `effectiveness()` 逐项相乘 | `calculateRestraintMultiples()` 2v2 四对相乘 |
| 复合技能属性 | 拆分后相乘 | `element[2]` 相乘 |
| 本系判定 | `move_type in attacker.types` | `involve()`：单属性技能任一匹配；**双属性技能要求完全同对** |
| 本系可被强制 | 无 | `force_involve`（效果 2490） |

**差异点**：双属性技能的本系判定（上游更严）；我们目前 48 只没有双属性技能，影响为 0。

## 3. 伤害修正管线（我们缺的部分）

上游 `DamagePhase` 固定 11 个阶段（顺序即机制）：

```
GUARD_DETECT → AMP → AMP_EXTRA → REDUCE_TRAIT → REDUCE_FLAT
→ REDUCE_PCT → FLOOR → CAP → BLOCK → DETECT → FINAL_CORRECT
```

- `REDUCE_TRAIT`：坚硬这类**乘法**减伤，早于保底；
- `AMP`/`AMP_EXTRA`：通用增伤（加法）与“额外提升 X%”（乘法）分开；
- `REDUCE_FLAT`/`REDUCE_PCT`：点数减伤 vs 百分比减伤（加法槽 + 乘法槽）；
- `FLOOR`/`CAP`/`BLOCK`：保底、锁伤、挡伤（上游注明 FLOOR/CAP 目前零注册）；
- `DETECT`/`FINAL_CORRECT`：反伤/受击检测、不可击穿的最终修正。

我们目前只有：`_apply_reduction`（单个乘法减伤）+ `_apply_immunity`，**没有阶段顺序、增伤分类、保底/锁伤/挡伤**。

## 4. 其他上游有、我们没有的

| 机制 | 上游 | 我们 |
|---|---|---|
| 无视防御百分比 | `defense_ignore_pct`（腐蚀者 15%） | 无 |
| 无视强化 | `boost_pierced`：防御/特防正等级视作 0 | 无 |
| “不会出现微弱” | `no_weakness`：克制 <1 钳到 1 | 无 |
| 克制倍率覆盖 | `restraint_view` | 无 |
| 威力视图哨兵 | `skill_power_view = -1` 未物化；0 是合法威力 | 无 |
| 粉伤/粉转真 | `pink_damage_pipeline`（固定/百分比、抗性、护罩） | 部分（固定伤害） |

## 5. 结论与建议

1. **公式层不用改**：双方一致，我们已有 34 条公式测试 + 125 组伤害校验；
2. **值得借鉴的是“阶段化伤害管线”**：把 `_apply_reduction`/`_apply_immunity`/增伤/保底/挡伤拆成有序阶段，未来 6v6 的魂印/套装大量依赖“时点先后”；
3. **可以逐步补的字段**：`defense_ignore_pct`、`boost_pierced`、`no_weakness`——它们都是“技能效果改数值”的通用开关，不改变主流程；
4. **不建议整体替换**：上游数据管线（SQLite/插件）未随仓库提供，且我们用 Python 已有完整 48 只数据与测试链。

## 附：验证方式

- 上游公式：`calculation.h` L78–85；
- 上游阶段：`damage_pipeline.h` L44–56、L159–171；
- 我们的公式：`reference/damage_model.py` `damage_distribution`；
- 我们的减伤：`seer/sim/battle.py` `_apply_reduction`。


## 6. 已补的三个通用字段（2026-11-21）

按第 4 节建议，已实现并可被技能文本触发：

| 字段 | 触发文本 | 行为 |
|---|---|---|
| `ignore_defense_pct` | “忽略对手防御值和特防值的 15%” | 计算伤害前把防御/特防按百分比折减 |
| `pierce_boost` | “无视对手能力提升状态 / 无视对手强化” | 防御/特防**正等级视作 0**，弱化保留 |
| `no_weakness` | “不会出现微弱” | 克制倍率 <1 时钳到 1 |

实现位置：`seer/engine/effects.py`（解析）、`seer/sim/battle.py`（结算）。
测试：`seer/sim/test_damage_modifiers.py` 3 条 + `seer/engine/test_effects.py` 解析断言。

**对当前排名的影响：0**——48 只现有技能文本里没有这三个关键词（已扫描），所以 v21 主榜无需重跑。


## 7. 伤害管线已落地（2026-11-21）

新增 `seer/sim/damage_pipeline.py`：固定 11 阶段，`DamagePipeline.register(phase, fn)` 注册回调，`run(ctx)` 按序执行并对每阶段结果取整（≥0）。

| 阶段 | 当前注册的机制 |
|---|---|
| `GUARD_DETECT` | 预留（受高伤检测/回满） |
| `AMP` | 攻击方 `damage_multiplier` / `type_damage_multiplier` |
| `AMP_EXTRA` | 概率倍伤（`damage_multiplier_chance`） |
| `REDUCE_TRAIT` | 特性减伤（坚硬） |
| `REDUCE_FLAT` | 预留（点数减伤） |
| `REDUCE_PCT` | 百分比减伤/易伤（`damage_taken_multiplier`） |
| `FLOOR` | 固定伤害追加、`floor_damage` 保底 |
| `CAP` | `damage_cap` 锁伤 |
| `BLOCK` | 首次非本系免疫 |
| `DETECT` | 预留（反伤/受击检测；反伤仍在 after-damage 结算以保留“致死档位”） |
| `FINAL_CORRECT` | 预留（不可击穿修正） |

**兼容性**：现有 48 只的结算顺序与旧实现一致（增伤 → 概率倍伤 → 特性减伤 → 易伤 → 固定伤害），v21 主榜无需重跑；`test_damage_pipeline` 5 条验证阶段顺序、保底/锁伤、挡伤、负值钳制。
