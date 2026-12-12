# 精灵特性（ability）实装审计

> 口径：**20/20 已映射**；回神/顽强/瞬杀按用户确认的 **3%** 实现。
> 代码：`seer/engine/abilities.py`；挂载点：`Combatant.from_pet`。

## 已实装

| 特性 | 效果 | 实现 kind |
|---|---|---|
| 流水/飞空/炎火/魔幻/叶绿/碎裂/战意/冰霜/平衡 | 对应属性技能伤害 +5% | `type_damage_multiplier` |
| 坚硬 | 受到伤害 −5% | `damage_reduction` |
| 精准 | 命中率 +5% | `accuracy_bonus` |
| 回避 | 被击中率 −5% | `evasion` |
| 会心 | 暴击率 +5%（验证 0.1275 ≈ 1/16+5%） | `crit_bonus` |
| 瞬杀 | **3%** 秒杀 | `ohko_chance` |
| 反击 | 受击 5% 对方攻击 −1 | `counter_debuff_chance` |
| 回神 | 体力 ≤1/8 时 **3% 回满血** | `low_hp_heal_chance` |
| 顽强 | 致死时 **3%** 留 1 血 | `survive_lethal_chance` |
| 慌张 | 受普通攻击 3% 使对方害怕 | `counter_status_chance` |
| 坚韧 | 受击 5% 自身特防 +1 | `counter_stat_chance` |
| 借风 | 受击 5% 自身速度 +1 | `counter_stat_chance` |

## 48 只分布

| 特性 | 数量 | 代表精灵 |
|---|---|---|
| 未开启 | 11 | 佩罗姆、精灵头目、厄斯沃姆 等 |
| 坚硬 | 8 | 盖亚、丽莎布布、鲁斯王、艾克里桑 |
| 会心 | 7 | 肯扎特、谱尼、泰瑞、菲尼克斯 |
| 精准 | 3 | 阿尔达拉、阿葵丽亚、可泰勒 |
| 回避 | 3 | 阿哆啦、火刃、布莱克 |
| 回神 | 2 | 雷伊、始祖灵兽 |
| 流水 | 2 | 鲁斯王、巴贝特 |
| 其余 13 种 | 各 1 | 洛吉拉斯/萨格罗斯/哈莫雷特 等 |

## 资料与敏感性

- 来源：[精灵图鉴·特性](https://wiki.len-chat.ca/index.php?title=%E7%89%B9%E6%80%A7)、[4399](https://news.4399.com/seer/txxg/)、[87pk](https://www.87pk.com/news/14005.html)；
- 瞬杀敏感性：克拉肯 vs 迪符特 200 局，0.3%→13.5%，3%→21.0%；
- 当前主榜 v18 按 3% 口径（克拉肯 55.6%→59.0%）。

## 说明

- 自动审计输出在 `abilities_audit_generated.md`（本文件为手工维护版）；
- 回神/反击存在第二种资料解释，当前按用户确认/图鉴口径。
