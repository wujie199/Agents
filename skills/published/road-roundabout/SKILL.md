---
name: road-roundabout
description: 绘制环岛 / 环形交叉口 / 转盘平面图（CAD 风格 SVG）。当用户要画环岛、环形交叉口、圆形路口、转盘，或提到中心岛半径、环道宽度、进出口道、渠化岛时使用本技能。
---

# 环岛（环形交叉口）平面图（road-roundabout）

## 何时使用

用户需求符合以下任一情况时使用本技能并调用 `draw_road`（`road_type: "roundabout"`）：

- 「画一个环岛 / 环形交叉口 / 转盘 / 圆形路口」
- 提到中心岛半径、环道宽度、环道车道数、接入道路条数、进出口道、渠化岛
- 需要 CAD 风格环岛平面图（含环行导向箭头、斑马线、停止线）

不适合：普通十字路口 → `road-intersection`；弯道路段 → `road-curve`。

## 调用方式

```json
{
  "road_type": "roundabout",
  "params": { "island_radius": 12, "ring_width": 12, "lanes": 2, "leg_count": "4", "leg_length": 36 }
}
```

环岛按**右侧通行、逆时针环行**绘制（中国/大陆规则）。

## 参数表（单位：米）

| 参数 | 类型 | 默认值 | 范围 / 约束 | 说明 |
| --- | --- | --- | --- | --- |
| `island_radius` | number | 12 | 4–200 | 中心岛半径 Ri |
| `ring_width` | number | 12 | 4–60 | 环道宽度（车行道） |
| `lanes` | integer | 2 | 1–5 | 环道车道数 |
| `leg_count` | string | `"4"` | `"3"` / `"4"` | 接入道路条数（3 条或 4 条，均匀分布） |
| `leg_length` | number | 36 | 14–500 | 接入道路自环岛外缘向外的长度 |
| `approach_half_width` | number | 7 | 3–15，且 < `island_radius + ring_width − 1.5` | 进口道半幅宽（含双向） |
| `lane_width` | number | 3.5 | 2.4–5 | 进出口道单车道宽度（用于推算每方向车道数） |
| `sidewalk` | number | 2.5 | 0–15 | 进口道人行道宽度；0 = 不画 |
| `crosswalks` | boolean | `true` | true / false | 是否绘制斑马线和停止线 |
| `label` | string | `""` | — | 图面文字标注 |

### 推导尺寸

- 环岛外缘半径 `Ro = island_radius + ring_width`
- 进口道每方向车道数 `= max(1, floor(approach_half_width / lane_width))`，实际车道宽 `= approach_half_width / 每方向车道数`
- `approach_half_width` 过大会报错；需满足 `approach_half_width + sidewalk < Ro` 的合理范围，否则减小宽度或增大环岛尺寸

## 场景 → 参数建议

| 用户说法 | 参数 |
| --- | --- |
| 「标准四路环岛，中心岛半径 10m，环道宽 10m」 | `{ "island_radius": 10, "ring_width": 10, "lanes": 2, "leg_count": "4" }` |
| 「三路环岛 / Y 型环岛」 | `{ "leg_count": "3" }` |
| 「大型环岛，环道 3 车道」 | `{ "island_radius": 16, "ring_width": 15, "lanes": 3, "leg_length": 45 }` |
| 「只要环岛，进出口道短一点」 | `{ "leg_length": 20 }` |
| 「不要斑马线」 | `{ "crosswalks": false }` |

## 调用示例

```json
{
  "road_type": "roundabout",
  "params": { "island_radius": 12, "ring_width": 12, "lanes": 2, "leg_count": "4", "leg_length": 36, "approach_half_width": 7, "sidewalk": 2.5, "crosswalks": true },
  "caption": "中心广场环岛平面图"
}
```

## 输出与回复规范

- 界面已展示 SVG，**不要**粘贴源码。
- 回复 2–4 句中文：中心岛半径、外缘半径、环道宽度与车道数、接入道路数量、环行方向（逆时针）、是否含渠化岛/斑马线。
- 若报宽度约束错误，按提示调整 `approach_half_width` / `island_radius` 后重试一次。
