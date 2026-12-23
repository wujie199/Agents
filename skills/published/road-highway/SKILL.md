---
name: road-highway
description: 绘制高速公路 / 快速路平面图（CAD 风格 SVG）。当用户要画高速公路、快速路、全封闭道路、中央分隔带、左侧路缘带、硬路肩、土路肩、防撞护栏或高等级公路横断面布置时使用本技能。
---

# 高速公路 / 快速路平面图（road-highway）

## 何时使用

用户需求符合以下任一情况时使用本技能并调用 `draw_road`（`road_type: "highway"`）：

- 「画一段高速公路 / 快速路 / 高速路平面图」
- 提到中央分隔带、左侧路缘带、硬路肩、土路肩、防撞护栏、中央护栏
- 需要高等级公路标准横断面布置与车道标线、导向箭头、桩号

不适合：普通城市道路（无中分带/硬路肩）→ `road-straight`；弯道 → `road-curve`。

## 调用方式

```json
{
  "road_type": "highway",
  "params": { "length": 200, "lanes": 3, "lane_width": 3.75, "median_width": 3.0, "shoulder": 3.0 }
}
```

## 参数表（单位：米）

| 参数 | 类型 | 默认值 | 范围 | 说明 |
| --- | --- | --- | --- | --- |
| `length` | number | 200 | 30–5000 | 路段长度 |
| `lanes` | integer | 3 | 1–6 | **单侧**车道数（双向 = `lanes × 2`） |
| `lane_width` | number | 3.75 | 2.5–5 | 单车道宽度 |
| `median_width` | number | 3.0 | 0–20 | 中央分隔带总宽；0 = 不画中分带 |
| `inner_shoulder` | number | 0.75 | 0–5 | 单侧左侧路缘带宽度（中分带与车道之间） |
| `shoulder` | number | 3.0 | 0–10 | 单侧硬路肩宽度 |
| `earth` | number | 0.75 | 0–8 | 单侧土路肩宽度 |
| `barrier` | boolean | `true` | true / false | 是否绘制中央防撞护栏与外侧护栏（含立柱刻度） |
| `label` | string | `""` | — | 图面文字标注 |
| `start_chainage` | number | 0 | 任意 | 起点桩号（米） |

### 推导尺寸

- 单侧路基半宽 `= median_width / 2 + inner_shoulder + lanes × lane_width + shoulder + earth`
- 路基总宽 `= median_width + 2 × (inner_shoulder + lanes × lane_width + shoulder + earth)`
- 默认值下：`3.0 + 2 × (0.75 + 3×3.75 + 3.0 + 0.75) = 34.5 m`

## 场景 → 参数建议

| 用户说法 | 参数 |
| --- | --- |
| 「双向六车道高速公路」 | `{ "lanes": 3, "lane_width": 3.75, "median_width": 3.0, "shoulder": 3.0 }` |
| 「双向八车道」 | `{ "lanes": 4, "lane_width": 3.75, "median_width": 3.5, "shoulder": 3.0 }` |
| 「城市快速路，双向四车道，路基 25 米」 | `{ "lanes": 2, "lane_width": 3.5, "median_width": 2.0, "inner_shoulder": 0.5, "shoulder": 2.5, "earth": 0.75 }`（可按公式微调） |
| 「不要护栏」 | `{ "barrier": false }` |
| 「只要 120 米长的一段」 | `{ "length": 120 }` |

## 调用示例

```json
{
  "road_type": "highway",
  "params": { "length": 300, "lanes": 3, "lane_width": 3.75, "median_width": 3.0, "inner_shoulder": 0.75, "shoulder": 3.0, "earth": 0.75, "barrier": true },
  "caption": "G15 高速 K12+000～K12+300 标准段"
}
```

## 输出与回复规范

- 界面已展示 SVG，**不要**粘贴源码。
- 回复 2–4 句中文：长度、双向车道数、中分带与路缘带/硬路肩/土路肩宽度、路基总宽、是否设护栏。
- 图面包含：中分带、车道标线、内外边线、硬路肩与土路肩填充、中央及外侧护栏、导向箭头、桩号与尺寸标注。
