# 赛尔号信息库（SQLite + JSON + 可读表）

生成：

```bash
python tools/bwiki_all_skills.py     # 抓 BWIKI：每只精灵的全部可学技能（约 1 分钟）
python tools/build_info_db.py        # 汇总成 SQLite / JSON / Markdown
```

产物：

- `data/seer_info.db`（SQLite）
- `data/build/seer_info.json`（JSON 快照）
- `data/build/bwiki_skills.json`（BWIKI 原始技能数据）
- `data/build/all_skills_by_pet.md`（每只精灵一节的可读技能表）

## 表结构

| 表 | 主键 | 内容 |
|---|---|---|
| `pets` | `pet_key` | 49 只：ID/名称/属性/等级/性格/个体/特性/flag/来源；面板 `stat_*`、种族值 `base_*`、学习力 `ev_*`、`in_roster` |
| `moves` | `move_id` | 715 条：`S10611` = BWIKI 官方技能序号，`MV…` = 配置补充；属性/类别/威力/命中/PP/先制/暴击率/效果文本/`effect_spec`/来源 |
| `pet_skills` | `(pet_key, move_id)` | **821 条可学技能**（BWIKI 全量），含学习等级、`equipped` 是否当前携带 |
| `pet_moves` | `(pet_key, slot)` | 当前四技能槽位 |
| `abilities` | `name` | 20 种特性说明 + 被动结构 |
| `buffs` | `buff_id` | 32 条主场/专属 Buff（数值/覆盖/被动） |
| `type_chart` | `(attack, defend)` | 属性克制倍率 |
| `meta` | `key` | 版本、时间、计数、缺口 |

## 常用查询

```sql
-- 卡拉巨龙能学的全部技能
SELECT ps.level, m.name, m.type, m.power, m.accuracy, ps.equipped
FROM pet_skills ps JOIN moves m ON m.move_id = ps.move_id
WHERE ps.pet_key = '626_卡拉巨龙' ORDER BY ps.level;

-- 哪些精灵能学“巨龙灵光闪”
SELECT p.name, ps.level FROM pet_skills ps
JOIN pets p ON p.pet_key = ps.pet_key
JOIN moves m ON m.move_id = ps.move_id
WHERE m.name = '巨龙灵光闪' ORDER BY p.name;

-- 全部 150 威力技能（含可学池）
SELECT DISTINCT name, type, category FROM moves WHERE power >= 150 ORDER BY name;

-- 技能池规模排名
SELECT p.name, COUNT(*) AS n FROM pet_skills ps JOIN pets p ON p.pet_key = ps.pet_key
GROUP BY p.pet_key ORDER BY n DESC LIMIT 10;
```

## 口径与缺口

- **技能来源**：BWIKI 精灵页 `技能=ID-等级;…` 字段；技能详情来自 `技能:ID` 页，707 个去重技能全部解析成功。
- **技能 ID**：BWIKI 官方序号（`official_id` 列）；配置里独有的 8 个技能用 `MV+哈希`。
- **学习等级 0**：页面未标注等级（初始/活动技能）。
- **魂印**：数据源未收录，暂缺；补入时新增 `soul_marks` 表。
- **范围**：49 个 YAML（48 只榜单 + 99 级卡鲁克斯）；鲁斯王 `_a/_b` 两种配置各一行。

## 测试

`tools/test_build_info_db.py`：表计数（715/821/32/48）、每只精灵 4 个槽位、技能字段合法、`effect_spec` 可解析、JSON 快照一致。
