import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

# 提前导入包：包的 __init__ 会注册裸名 ``mipchain`` 的模块别名与内置名，
# 使 tests/test_core.py 中 ``mipchain.MipChain`` 的写法在 pytest 下可解析。
import imgmipchain  # noqa: E402,F401
