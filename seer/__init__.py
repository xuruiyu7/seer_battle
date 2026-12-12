"""赛尔号 6v6 策略 AI —— 规则引擎与模拟器。

P0 阶段只搭最小骨架：

- `seer.engine`：数据加载、能力值、伤害分布、自定义 buff hook、战斗单位；
- `seer.sim`：后续加入 `Battle.reset/step/clone/observe` 与 JSONL 日志。

依赖约定：只用 Python 标准库；伤害/能力值公式复用 `reference/damage_model.py`，
避免"参考实现"和"引擎"两份公式各自漂移。
"""
