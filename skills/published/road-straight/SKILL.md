---
name: road-straight
description: 绘制直线道路 / 城市道路平面图（CAD 风格 SVG）。当用户要画直路、直线路段、城市道路、双向几车道、路幅横断面、人行道、路肩、中央分隔带或带斑马线的道路平面图时使用本技能。
---

# 直线 / 城市道路平面图（road-straight）

## 何时使用

用户的需求符合以下任一情况时，使用本技能并调用 `draw_road`（`road_type: "straight"`）：

- 「画一段直线道路 / 直路 / 城市主干路 / 次干路 / 支路平面图」
- 提到道路长度、双向几车道、车道宽度、路幅宽度、人行道、路肩、中央分隔带、斑马线/人行横道
- 需要 CAD 风格的直线路段平面布置图（含边线、车道分界线、中心线、桩号、尺寸标注）

不适合：弯道 → `road-curve`；路口 → `road-intersection`；环岛 → `road-roundabout`；高速/快速路 → `road-highway`。

## 调用方式

调用 `draw_road` 工具：

```json
{
  "road_type": "straight",
  "params": { "length": 120, "lanes": 2, "lane_width": 3.5, "shoulder": 0.75, "sidewalk": 2.0, "median": 0, "centerline": "solid", "crosswalk": false }
}
```

工具返回 `{ road_type, svg, summary, meta }`，SVG 由界面自动展示。

## 参数表（单位：米）

| 参数 | 类型 | 默认值 | 范围 | 说明 |
| --- | --- | --- | --- | --- |
| `length` | number | 120 | 5–3000 | 道路长度 |
| `lanes` | integer | 2 | 1–8 | **单侧**车道数（双向 = `lanes × 2`） |
| `lane_width` | number | 3.5 | 2–7 | 单车道宽度 |
| `shoulder` | number | 0.75 | 0–10 | 单侧路肩宽度；0 = 不画路肩 |
| `sidewalk` | number | 2.0 | 0–15 | 单侧人行道宽度；0 = 不画人行道 |
| `median` | number | 0 | 0–20 | 中央分隔带总宽；0 = 不画中央分隔带 |
| `centerline` | string | `"solid"` | `solid` / `dashed` / `double` / `none` | 中心线形式（实线 / 虚线 / 双实线 / 不画） |
| `crosswalk` | boolean | `false` | true / false | 是否在路段末端绘制斑马线与停止线 |
| `label` | string | `""` | — | 图面上方的文字标注 |
| `start_chainage` | number | 0 | 任意 | 起点桩号（米），用于 K 桩号标注 |

### 由参数推导的图面尺寸（用于核对用户要求）

- 车行道半宽 = `median / 2 + lanes × lane_width`
- 路幅总宽 `B` = `median + 2 × (lanes × lane_width + shoulder + sidewalk)`
- 用户给定「双向四车道」→ `lanes = 2`；「双向六车道」→ `lanes = 3`
- 用户给定总路幅宽度 `B` 时，先取默认 `shoulder`、`sidewalk`、`median`，反算
  `lane_width = (B − median − 2 × (shoulder + sidewalk)) / (2 × lanes)`，结果需在 2–7 之间；超出则优先调整 `sidewalk` / `shoulder`，或向用户说明。

## 场景 → 参数建议

| 用户说法 | 参数 |
| --- | --- |
| 「30 米宽的城市主干路，双向六车道，带人行道」 | `{ "length": 200, "lanes": 3, "lane_width": 3.5, "shoulder": 0.75, "sidewalk": 3.5, "median": 1.5 }` |
| 「双向四车道，中间有绿化分隔带」 | `{ "lanes": 2, "median": 2.0, "centerline": "solid" }` |
| 「双黄线 / 双实线中心线」 | `{ "centerline": "double" }` |
| 「画到路口前的斑马线」 | `{ "crosswalk": true }` |
| 「不要人行道和路肩」 | `{ "sidewalk": 0, "shoulder": 0 }` |
| 「虚线中心线」 | `{ "centerline": "dashed" }` |

## 调用示例

```json
{
  "road_type": "straight",
  "params": { "length": 150, "lanes": 2, "lane_width": 3.5, "shoulder": 0.75, "sidewalk": 2.5, "median": 1.5, "centerline": "double", "crosswalk": true },
  "caption": "滨江路标准段平面图"
}
```

## 输出与回复规范

- 调用成功后，界面已展示 SVG。**不要**在回复里粘贴 SVG 源码或 XML。
- 用 2–4 句中文总结：长度、双向车道数、路幅总宽组成、特殊要素（中分带/斑马线等），可引用返回的 `summary`。
- 若引擎报参数错误，按错误提示修正后重试一次；不要凭空杜撰图面内容。
