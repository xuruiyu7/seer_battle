# 网上开源实现调研：有没有可复用的对战引擎？

本机扫描：`Documents/Downloads/Desktop` 下**没有** git 仓库（本项目也不是 git 仓库）。
以下为 GitHub 上找到的相关项目（2026-11-16 检索）。

| 项目 | 语言/许可 | 内容 | 可复用性 |
|---|---|---|---|
| [deepdiver-997/simulation-battle-system](https://github.com/deepdiver-997/simulation-battle-system) | C++20 / **Apache-2.0** | 赛尔号机制口径的回合制对战引擎；FSM + 时点桶 + 效果插件；含伤害管线、粉伤、异常、AI 训练文档 | **高**：可作 oracle 交叉验证，或按 Apache-2.0 移植代码（需署名） |
| [waterfast/seer-battle](https://github.com/waterfast/seer-battle) | Lua / **无许可证** | 赛尔号页游战斗系统的 Lua 实现（basescripts/gamethread/gamelogic） | 只能读语义，**不能复制代码**（无授权） |
| [BaiSugar/kose_seer](https://github.com/BaiSugar/kose_seer) | TypeScript / **AGPL-3.0** | 怀旧服服务端重实现（含战斗） | 传染性许可，商用/闭源不友好；可参考协议 |
| [arcadia-eternity](https://github.com/arcadia-eternity/arcadia-eternity) | TypeScript / MIT | **赛尔号2（约瑟传说）** 对战模拟器 | 规则不同，不适用 |

## 关键发现：伤害公式与引擎一致

`simulation-battle-system` 的 `include/numerical-calculation/calculation.h`：

```cpp
damage = (0.84 * Attack / Defense * power + 2) * restraint
       * (217 + rand() % 39) / 255;
damage *= 1.5;  // STAB
```

`0.84 = 42/50`，等价于我们的 `(等级×0.4+2)×威力×攻击/防御/50+2`，随机 217–255，本系 ×1.5——**公式口径完全一致**，可作为独立实现的交叉验证。

它还实现了我们没做的：伤害修正管线（增伤/减伤/保底/锁伤/挡伤分阶段）、粉伤与粉转真、抗性、时点顺序文档。这些是我们后续（尤其 6v6）可以借鉴的部分。

## 建议

1. **短期**：把 `simulation-battle-system` 当“第二意见”oracle——挑 10–20 个技能/对局，和我们的 `damage_model`/引擎逐项比对（它 Apache-2.0，引用合法）；
2. **中期**：按它的“时点桶 + 效果注册表”重构我们的事件顺序文档（我们已有回合末顺序，但缺统一的时点表）；
3. **不整体替换**：它的数据管线（SQLite/插件）未随仓库提供，构建成本高；我们的 Python 引擎已有 48 只数据 + 287 条测试，替换不划算；
4. **Lua 实现**：语义参考可以（尤其页游原始判定），但**不能拷代码**；`kose_seer` 是 AGPL，谨慎。

## 下一步（待你确认）

- A. 我拉取 `simulation-battle-system` 的伤害/时点源码（API，不 clone），写一份与我们的逐项差异表；
- B. 你提供它的在线调试台 token 使用权限，我用它跑几局作为 oracle；
- C. 先不动，继续现有引擎。
