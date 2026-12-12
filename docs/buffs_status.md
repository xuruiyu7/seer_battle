# 精灵专属 Buff 实装状态（2026-11-13）

> 数据：`data/custom_buffs.json`（32 条规则）
> 目标：说明“哪些 buff 真的进对战了、哪些还只是记录”。

## 1. 已实装（完整）

**挂载**：`Combatant.from_pet()` 自动按序号挂载规则（`buff_for()`）；`stat_mods` 只在显式传入时叠加（面板值已含这些加成，避免重复）。

**被动**（8 种）：`priority_vs_status`、`damage_multiplier`、`damage_reflect`、`first_non_stab_immunity`、`on_switch_in`、`damage_reduction`、`crit_rate_override`、`heal_to_full_on_zero_damage`。

**技能覆盖**（`move_overrides` 的全部字段）：
| 字段 | 行为 |
|---|---|
| `pp` / `accuracy` / `power` / `power_delta` | PP、命中、威力覆盖 |
| `priority` | 先制等级 |
| `crit_rate` | 该技能暴击率（≥1 即必暴） |
| `power_formula` | 三种公式：`base + min(55, opp_base_spe - self_base_spe)`、`iv * 5`、`max_hp / 2 + iv` |
| `power_multiplier_condition` | `moved_first`（先手威力×）、`self_hp_below`（残血威力×） |
| `replace_effects` / `add_effects` | 替换/追加效果 |

**效果原语**（41 种全部有映射）：
- 能力：`stat_stage`（含 accuracy→acc）、`clear_positive_stages`、`clear_stages`、`immune_stat_drop`、`copy/transfer_negative_stages`
- 状态：`status`（含 duration）、`status_on_miss`
- 伤害：`fixed_damage`/`damage`、`damage_fraction_current_hp`、`damage_fraction_stat`、`damage_both`、`recoil_fraction_damage`、`self_damage_fraction_current_hp`、`damage_on_miss`、`multi_hit_by_hp_loss`、`reduce_max_hp`
- 回复：`heal`（`opp_spe_stat`、`self_spd * 2/5`、value、fraction）、`heal_per_turn`、`heal_on_ko`、`heal_both`、`heal_opponent`、`heal_if_cleared`、`passive_heal_inversion`
- 会心：`guaranteed_crit`、`self_guaranteed_crit_received`、`immune_crit_damage`、`on_crit_received`
- 其它：`priority_bonus`（性别/弱点条件）、`self_faint`、`restore_pp_all`、`field_effect`（每回合 `stat_stage`）

**验证**：`seer/sim/test_battle.py::test_all_buff_moves_execute` 会遍历“有精灵数据”的所有 buff 技能各打一回合，当前 **21 个技能全部正常结算**；另有 4 条专项测试（深冻回血/固伤、烈焰冲撞灼伤+反伤、幻化千鸟持续回复、三种威力公式）。

## 2. 仍然受限的边角

| 缺口 | 影响 |
|---|---|
| `field_effect` 的 `effect` 字符串语义（`use_lower_attack_stat`、`change_types_to_mechanical`） | 目前只结算其 `per_turn` 能力变化；字符串语义未实现（涉及改基础攻击/改属性） |
| `passive_on_hit`（`set_base_atk_to_opponent_higher_atk`） | 记录未执行 |
| 无精灵数据的 23 条规则（阿克希亚、纳多雷等） | 规则已加载，但对应精灵不在当前 48 只名单里，无法对战验证 |

## 3. 实装后的变化（v3 → v7）

- 前 3 不变：迪符特 79.4% → 77.2%、萨格罗斯 75.2% → 73.5%、谱尼 73.7% → 72.8%。
- 明显上升：精灵头目 28.1%→40.7%（深冻回血/固伤）、克拉肯 49.1%→62.3%、洛吉拉斯 23.3%→38.2%（烈焰冲撞灼伤+反伤）。
- 新榜文件：`data/build/1v1_mix10_v7.json` / `1v1_mix10_v7.md`；对局总表与矩阵均已用 v7 重生成。

## 4. 关于「精灵头目」和「托尼」

- `data/pets/160_*.yaml` 的 `name` 是 **精灵头目**，buff 名 **斯托利亚**（id 160）。
- 全库没有叫「托尼」的精灵。
- 斯托利亚实装效果：极寒之地（必中 + 按速度差加威力，上限 +55）、冰雪天（自身特攻+1，对方速度-2、攻/特攻/特防-1）、深冻（PP5、先制+1、冻伤、按对方速度回血 + 1/6 固伤）。
- 单挑表现：100% 胜哈尔翼蜂，最怕洛吉拉斯（火克冰，0%）。
