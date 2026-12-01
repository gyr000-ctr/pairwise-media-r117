# imgdctcodec

## 题面（可直接粘贴）

DCT 编码（8x8 变换 + 量化表 + 之字形）。约束：必须实现二维 8x8 DCT（与直接定义式 ≤1e-9）并用量化表量化，之字形扫描索引与解析式 ≤1e-12；反量化反变换往返误差随质量因子单调下降（可测）；质量因子 100 时往返误差 ≤1e-6；直流系数必须单独处理且互不相关（可测）；10 万像素不超过 900 ms；非法质量因子与非法块尺寸可区分报错。 工作目录为仓库内的 imgdctcodec/。 验收：cd imgdctcodec && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgdctcodec && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
