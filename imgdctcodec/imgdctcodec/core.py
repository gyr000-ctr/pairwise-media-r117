"""imgdctcodec 核心 API（初始未实现，仅标准库）。"""


class DctCodec:
    def __init__(self, quality):
        """构造"""
        raise NotImplementedError

    def encode(self, image):
        """编码"""
        raise NotImplementedError

    def decode(self, coeffs):
        """解码"""
        raise NotImplementedError
