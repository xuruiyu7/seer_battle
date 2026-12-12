"""模拟器骨架（P0）。

`Battle` 提供计划里约定的四个入口：`reset / step / clone / observe`，
外加 `to_log()` / `write_jsonl()` 输出附录 C 格式的一行一局日志。

P0 只做 1v1 固定配置：没有换人、没有状态、没有能力等级、没有属性克制表
（`type_mult` 固定 1），先把"结算顺序 + 伤害分布 + 日志"这条链路打通。
"""

from seer.sim.battle import Action, Battle, sample_damage

__all__ = ["Action", "Battle", "sample_damage"]
