---
name: road-curve
description: 绘制弯道 / 圆曲线道路平面图（CAD 风格 SVG）。当用户要画转弯路段、弯道、圆弧道路、圆曲线、匝道弯道，或给出半径 R、转角/偏角、切线长等曲线要素时使用本技能。
---

# 圆曲线 / 弯道平面图（road-curve）

## 何时使用

用户的需求符合以下任一情况时使用本技能并调用 `draw_road`（`road_type: "curve"`）：

- 「画一个弯道 / 转弯路段 / 圆弧形道路」
- 给出圆曲线半径 `R`（如 R=60m）、转角/偏角（如 60°）、曲线长、切线长
- 需要标注曲线要素（R、α、T、L、JD 交点、ZY/YZ 点）的弯道平面图
- 需要带直线引入段/引出段的弯道平面布置

不适合：纯直线 → `road-straight`；路口转弯 → `road-intersection`；环岛 → `road-roundabout`。

## 调用方式

```json
{
  "road_type": "curve",
  "params": { "radius": 60, "angle": 60, "lanes": 2, "lane_width": 3.5, "lead": 20 }
}
```

引擎按**左转弯**布置：道路沿 +x 进入，逆时针转过 `angle` 度；默认两侧各 `lanes` 条车道（右侧通行）。

## 参数表（单位：米 / 度）

| 参数 | 类型 | 默认值 | 范围 / 约束 | 说明 |
| --- | --- | --- | --- | --- |
| `radius` | number | 60 | 8–2000，且必须 > 道路半幅宽 + 0.5 | 圆曲线半径（中心线） |
| `angle` | number | 60 | 5–170 | 转角（偏角，度，左转） |
| `lanes` | integer | 2 | 1–6 | **单侧**车道数（双向 = `lanes × 2`） |
| `lane_width` | number | 3.5 | 2–7 | 单车道宽度 |
| `shoulder` | number | 0.75 | 0–10 | 单侧路肩宽度；0 = 不画 |
| `sidewalk` | number | 2.0 | 0–15 | 单侧人行道宽度；0 = 不画 |
| `lead` | number | 20 | 0–300 | 起终点切线直线引入/引出段长度；0 = 纯圆弧 |
| `centerline` | string | `"dashed"` | `dashed` / `solid` / `double` / `none` | 中心线形式 |
| `label` | string | `""` | — | 图面文字标注 |
| `start_chainage` | number | 0 | 任意 | 起点桩号（米） |

### 由参数推导的曲线要素（用于回复与核对）

- 道路半幅宽 = `lanes × lane_width + shoulder + sidewalk`
- 切线长 `T = R × tan(α/2)`
- 曲线长 `L = R × α(弧度)`，`α(弧度) = angle × π / 180`
- 外距 `E = R × (1/cos(α/2) − 1)`（如需在回复中补充）
- 引擎返回的 `meta.arc_length`、`meta.tangent_length` 为精确值，可直接引用

## 场景 → 参数建议

| 用户说法 | 参数 |
| --- | --- |
| 「R=60，转角 60°，双车道」 | `{ "radius": 60, "angle": 60, "lanes": 2 }` |
| 「半径 100 米，转弯 90 度，双向四车道」 | `{ "radius": 100, "angle": 90, "lanes": 2 }` |
| 「急弯，半径 30 米，转角 120°」 | `{ "radius": 30, "angle": 120, "lanes": 1, "lane_width": 3.5 }` |
| 「不要引入直线段」 | `{ "lead": 0 }` |
| 「带人行道和路肩」 | `{ "shoulder": 1.0, "sidewalk": 2.5 }` |
| 「太小的半径报错」 | 检查 `radius > lanes×lane_width + shoulder + sidewalk + 0.5`，适当增大 `radius` 或减小宽度后重试 |

## 调用示例

```json
{
  "road_type": "curve",
  "params": { "radius": 80, "angle": 75, "lanes": 2, "lane_width": 3.5, "shoulder": 1.0, "sidewalk": 2.5, "lead": 25 },
  "caption": "山区公路 K1+200 圆曲线段"
}
```

## 输出与回复规范

- 界面已自动展示 SVG，**不要**粘贴 SVG 源码。
- 回复中用 2–4 句中文总结：半径、转角、曲线长、切线长、车道数与路幅总宽；可引用 `summary`。
- 引擎会标注 R、α、T、L、JD 交点、ZY（直圆点）/YZ（圆直点）与沿中心线的桩号。
