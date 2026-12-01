"""imgmipchain 核心 API（初始未实现，仅标准库）。"""


class MipChain:
    def __init__(self, max_aniso, lod_bias):
        """构造"""
        raise NotImplementedError

    def axes(self, du, dv):
        """椭圆轴"""
        raise NotImplementedError

    def weights(self, lod):
        """两级权重"""
        raise NotImplementedError
