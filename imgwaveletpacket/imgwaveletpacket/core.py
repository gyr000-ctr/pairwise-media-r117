"""imgwaveletpacket 核心 API（初始未实现，仅标准库）。"""


class WaveletPacket:
    def __init__(self, max_level, cost):
        """构造"""
        raise NotImplementedError

    def best_basis(self, image):
        """最优基"""
        raise NotImplementedError

    def reconstruct(self, image):
        """重构"""
        raise NotImplementedError
