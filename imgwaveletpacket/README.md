# imgwaveletpacket

## 题面（可直接粘贴）

小波包分解（最优基选择 + 代价函数）。约束：必须构建完整小波包树并按熵代价自底向上选择最优基，最优基代价与暴力枚举全部基的最小代价一致（≤1e-9）；树的层数 = floor(log2(min(w,h)))（≤1e-12）；选定基必须覆盖全部频带且互不重叠（可测）；重构必须无损（≤1e-9）；10 万像素不超过 900 ms；非法层数上限与非法代价函数可区分报错。 工作目录为仓库内的 imgwaveletpacket/。 验收：cd imgwaveletpacket && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgwaveletpacket && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
