# imgpredict

## 题面（可直接粘贴）

预测编码（行内预测 + 残差熵）。约束：必须实现多种预测模式（左/上/左上/平均）并按最小残差自适应选择，预测选择与逐像素暴力最优一致（≤1e-12）；残差熵必须低于原图熵（可测）；解码必须严格可逆（≤1e-12）；模式选择图必须可导出且与残差和为最小（≤1e-9）；10 万像素不超过 800 ms；非法模式集合与非法图像可区分报错。 工作目录为仓库内的 imgpredict/。 验收：cd imgpredict && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgpredict && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
