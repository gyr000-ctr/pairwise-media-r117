# imgmipchain

## 题面（可直接粘贴）

各向异性 Mip 链（椭圆足迹 + 三线性权重）。约束：必须按屏幕空间导数构造椭圆足迹，长短轴比与解析式 ≤1e-9；采样数必须按长短轴比自适应且有上限（可测）；三线性两级权重和为 1（≤1e-12）且随 LOD 单调过渡；各向同性时退化为双线性（≤1e-9）；10 万次采样不超过 500 ms；非法最大各向异性度与非法 LOD 偏置可区分报错。 工作目录为仓库内的 imgmipchain/。 验收：cd imgmipchain && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgmipchain && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
