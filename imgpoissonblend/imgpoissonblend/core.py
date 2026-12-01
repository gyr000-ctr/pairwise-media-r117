"""imgpoissonblend 核心 API（初始未实现，仅标准库）。"""


class PoissonBlend:
    def __init__(self, iters):
        """构造"""
        raise NotImplementedError

    def blend(self, dst, src, mask):
        """融合"""
        raise NotImplementedError

    def boundary(self, mask):
        """边界"""
        raise NotImplementedError
