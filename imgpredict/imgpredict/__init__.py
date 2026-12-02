"""imgpredict package: adaptive intra-prediction + residual entropy codec.

``Predict`` (with its error types and ``MODES``) is re-exported here so that
both ``imgpredict.Predict`` and ``from imgpredict import Predict`` work.  The
package is also exposed under the alias ``predict`` (pointing at this module),
so ``imgpredict.predict.Predict`` resolves as well.
"""

import sys as _sys

from .core import MODES, ImageError, ModeError, Predict  # noqa: F401

# Older spelling used in some callers; keep as distinct aliases.
InvalidModeError = ModeError
InvalidImageError = ImageError

# ``predict`` refers to this module, so ``predict.Predict`` is the codec.
predict = _sys.modules[__name__]

__all__ = [
    "Predict",
    "predict",
    "MODES",
    "ModeError",
    "ImageError",
    "InvalidModeError",
    "InvalidImageError",
]
