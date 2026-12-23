---
name: road-intersection
description: 绘制十字交叉口 / T 型（丁字）路口平面图（CAD 风格 SVG）。当用户要画路口、十字路口、丁字路口、平面交叉口、转弯半径、斑马线/停止线、导向箭头或交叉口渠化时使用本技能。
---

# 十字 / T 型交叉口平面图（road-intersection）

## 何时使用

用户需求符合以下任一情况时使用本技能并调用 `draw_road`（`road_type: "intersection"`）：

- 「画一个十字路口 / 交叉口 / 丁字路口 / T 型路口」
- 提到路口的转角半径（缘石转弯半径）、斑马线、停止线、导向箭头、进口道车道
- 需要 CAD 风格交叉口平面渠化图

不适合：直线路段 → `road-straight`；弯道路段 → `road-curve`；环形交叉口/转盘 → `road-roundabout`。

## 调用方式

```json
{
  "road_type": "intersection",
  "params": { "kind": "cross", "leg_length": 60, "lanes": 2, "lane_width": 3.5, "curb_radius": 12 }
}
```

## 参数表（单位：米）

| 参数 | 类型 | 默认值 | 范围 / 约束 | 说明 |
| --- | --- | --- | --- | --- |
| `kind` | string | `"cross"` | `cross` / `tee` | `cross` = 十字交叉口（四岔）；`tee` = T 型/丁字交叉口（南侧无支路，支路向北） |
| `leg_length` | number | 60 | 20–500，且 ≥ `lanes×lane_width + curb_radius + 14` | 各支路自交叉口中心算起的长度 |
| `lanes` | integer | 2 | 1–5 | **每个方向/每侧**车道数（单支路双向 = `lanes × 2`） |
| `lane_width` | number | 3.5 | 2.4–7 | 单车道宽度 |
| `curb_radius` | number | 12 | 1–60 | 缘石转弯半径（圆角半径） |
| `sidewalk` | number | 2.5 | 0–15 | 人行道宽度（沿道路外侧成带）；0 = 不画 |
| `crosswalks` | boolean | `true` | true / false | 是否绘制斑马线、停止线与导向箭头 |
| `label` | string | `""` | — | 图面文字标注 |

### 推导尺寸与约束

- 车行道宽 `= 2 × lanes × lane_width`（无中央分隔带）
- 转角圆弧与直线边线顺接；`leg_length` 不足时报错，优先增大 `leg_length` 或减小 `curb_radius` / `lanes`
- 斑马线布设在距路口 `curb_radius + 车行道半宽` 之后，停止线位于斑马线外侧，导向箭头位于各进口车道

## 场景 → 参数建议

| 用户说法 | 参数 |
| --- | --- |
| 「十字路口，双向四车道，转角半径 15 米」 | `{ "kind": "cross", "lanes": 2, "curb_radius": 15, "leg_length": 70 }` |
| 「丁字路口 / T 型路口」 | `{ "kind": "tee" }` |
| 「小区道路，单车道双向」 | `{ "lanes": 1, "lane_width": 3.5, "leg_length": 40, "curb_radius": 8 }` |
| 「只要渠化，不要斑马线」 | `{ "crosswalks": false }` |
| 「六车道主干路交叉口」 | `{ "lanes": 3, "lane_width": 3.5, "curb_radius": 15, "leg_length": 80 }` |

## 调用示例

```json
{
  "road_type": "intersection",
  "params": { "kind": "cross", "leg_length": 70, "lanes": 2, "lane_width": 3.5, "curb_radius": 15, "sidewalk": 3.0, "crosswalks": true },
  "caption": "人民路 × 建设路 交叉口平面图"
}
```

## 输出与回复规范

- 界面已展示 SVG，**不要**粘贴源码。
- 回复 2–4 句中文：交叉口形式（十字/T 型）、车道数、车行道宽、缘石转弯半径、是否含斑马线/停止线/导向箭头。
- 若报 `leg_length 过短`，按提示增大 `leg_length` 或减小 `curb_radius` 后重试一次。
