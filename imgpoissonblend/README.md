# imgpoissonblend

## 题面（可直接粘贴）

泊松融合（梯度域拼接 + 边界条件）。约束：必须解带 Dirichlet 边界的 Poisson 方程做无缝克隆，融合结果与稠密直接求解逐像素差 ≤1e-6；融合区域外的像素逐像素不变（≤1e-12）；融合区梯度与源图梯度逐像素一致（≤1e-6）；常量源图融合后与目标边界平滑过渡（可测）；1 万像素不超过 900 ms；非法掩码（全图）与非法区域可区分报错。 工作目录为仓库内的 imgpoissonblend/。 验收：cd imgpoissonblend && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgpoissonblend && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
