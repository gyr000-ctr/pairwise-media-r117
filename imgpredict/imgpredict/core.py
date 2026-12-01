"""imgpredict 核心 API（初始未实现，仅标准库）。"""


class Predict:
    def __init__(self, modes):
        """构造"""
        raise NotImplementedError

    def encode(self, image):
        """编码"""
        raise NotImplementedError

    def decode(self, residuals, modes):
        """解码"""
        raise NotImplementedError
