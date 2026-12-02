"""imgpredict: intra prediction + residual entropy coding (stdlib only).

Prediction modes
----------------
``left``        predict from the left neighbour ``x[r][c-1]``
``up``          predict from the neighbour above ``x[r-1][c]``
``upper_left``  predict from the diagonal neighbour ``x[r-1][c-1]``
``avg``         predict from the mean of the left and up neighbours

Boundary rules (every pixel has a prediction under every mode)
--------------------------------------------------------------
The first row has no neighbour above, the first column none to its left.
A missing ``left`` falls back to ``up`` and vice versa; a missing
``upper_left`` falls back to ``left``; ``0.0`` is used only at the very
top-left corner.  Concretely:

* ``(0, 0)``: every mode predicts ``0.0``;
* first row ``(0, c)``: every mode degrades to the left neighbour;
* first column ``(r, 0)``: every mode degrades to the neighbour above.

Adaptive selection
------------------
For every pixel the modes configured at construction are tried in order
and the one with the smallest ``|x - pred|`` wins (ties go to the mode
that comes first).  Each pixel is decided independently, so the choice is
identical to a per-pixel brute-force search and it also minimizes the
residual sum (sum of squared or absolute residuals).

Errors
------
``ModeError(ValueError)``  invalid mode collection / invalid mode map;
``ImageError(ValueError)`` invalid image or residual matrix.
Both derive from ``ValueError`` but are distinct types, so an illegal mode
selection can always be told apart from an illegal image.
"""

from __future__ import annotations

import math
import numbers

__all__ = [
    "Predict",
    "ModeError",
    "ImageError",
    "MODES",
]

#: Canonical mode names (values found in exported mode maps).
MODES = ("left", "up", "upper_left", "avg")

_MODE_CODES = {"left": 0, "up": 1, "upper_left": 2, "avg": 3}

#: Common spellings -> canonical name.
_ALIASES = {
    "left": "left",
    "l": "left",
    "west": "left",
    "prev": "left",
    "up": "up",
    "u": "up",
    "top": "up",
    "above": "up",
    "north": "up",
    "upper_left": "upper_left",
    "upperleft": "upper_left",
    "upper-left": "upper_left",
    "upper left": "upper_left",
    "upleft": "upper_left",
    "up-left": "upper_left",
    "up_left": "upper_left",
    "top_left": "upper_left",
    "topleft": "upper_left",
    "top-left": "upper_left",
    "ul": "upper_left",
    "nw": "upper_left",
    "diag": "upper_left",
    "diagonal": "upper_left",
    "avg": "avg",
    "average": "avg",
    "mean": "avg",
    "mid": "avg",
    "up_left_avg": "avg",
}


class ModeError(ValueError):
    """Invalid prediction-mode collection or invalid mode map."""


class ImageError(ValueError):
    """Invalid image or residual matrix."""


def _canonical_name(item):
    """Return the canonical mode name for *item*, or ``None``."""
    if not isinstance(item, str):
        return None
    return _ALIASES.get(item.strip().lower())


def _normalize_modes(modes):
    """Validate a mode collection; return a deduplicated name tuple."""
    if isinstance(modes, str):
        modes = [modes]
    if isinstance(modes, (set, frozenset)):
        # Set iteration order is hash-dependent (and salted per process);
        # canonical order keeps encoding deterministic.
        items = list(modes)
    elif isinstance(modes, (list, tuple)):
        items = list(modes)
    else:
        try:
            items = list(modes)
        except TypeError:
            raise ModeError(
                "modes must be a non-empty collection of mode names, "
                "got %r" % (modes,)
            ) from None
    if not items:
        raise ModeError("modes must not be empty")

    out = []
    seen = set()
    for item in items:
        canon = _canonical_name(item)
        if canon is None:
            raise ModeError(
                "unknown prediction mode %r (supported: %s)"
                % (item, ", ".join(MODES))
            )
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    if isinstance(modes, (set, frozenset)):
        out = [name for name in MODES if name in seen]
    return tuple(out)


def _check_image(matrix, what):
    """Validate a matrix; return ``(rows, cols, float rows)``."""
    if isinstance(matrix, (str, bytes, bytearray)):
        raise ImageError("%s must be a sequence of rows, not text" % what)
    if not isinstance(matrix, (list, tuple)):
        try:
            matrix = list(matrix)
        except TypeError:
            raise ImageError(
                "%s must be a sequence of rows, got %r" % (what, matrix)
            ) from None
    if len(matrix) == 0:
        raise ImageError("%s must not be empty" % what)

    checked = []
    width = None
    for r, row in enumerate(matrix):
        if isinstance(row, (str, bytes, bytearray)):
            raise ImageError(
                "%s row %d must be a sequence of numbers, not text"
                % (what, r)
            )
        if not isinstance(row, (list, tuple)):
            try:
                row = list(row)
            except TypeError:
                raise ImageError(
                    "%s row %d must be a sequence, got %r" % (what, r, row)
                ) from None
        if len(row) == 0:
            raise ImageError("%s row %d must not be empty" % (what, r))
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ImageError(
                "%s rows must all have the same length "
                "(%d vs %d at row %d)" % (what, width, len(row), r)
            )
        out_row = []
        for c, v in enumerate(row):
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                raise ImageError(
                    "%s pixel (%d,%d) must be a real number, got %r"
                    % (what, r, c, v)
                )
            v = float(v)
            if not math.isfinite(v):
                raise ImageError(
                    "%s pixel (%d,%d) must be finite, got %r"
                    % (what, r, c, v)
                )
            out_row.append(v)
        checked.append(out_row)
    return len(checked), int(width), checked


def _check_mode_map(mode_map, rows, cols):
    """Validate a mode map; return it as canonical-name rows."""
    if isinstance(mode_map, (str, bytes, bytearray)):
        raise ModeError("mode map must be a sequence of rows, not text")
    if not isinstance(mode_map, (list, tuple)):
        raise ModeError("mode map must be a sequence of rows")
    if len(mode_map) != rows:
        raise ModeError(
            "mode map has %d rows but residuals have %d rows"
            % (len(mode_map), rows)
        )
    out = []
    for r, row in enumerate(mode_map):
        if not isinstance(row, (list, tuple)):
            raise ModeError("mode map row %d must be a sequence" % r)
        if len(row) != cols:
            raise ModeError(
                "mode map row %d has %d entries but width is %d"
                % (r, len(row), cols)
            )
        out_row = []
        for c, name in enumerate(row):
            canon = _canonical_name(name)
            if canon is None:
                raise ModeError(
                    "unknown mode %r in mode map at (%d,%d)" % (name, r, c)
                )
            out_row.append(canon)
        out.append(out_row)
    return out


def _entropy(values, step=1e-6):
    """Shannon entropy (bits) of *values* on a fixed quantization grid."""
    n = len(values)
    if n == 0:
        return 0.0
    inv = 1.0 / step
    counts = {}
    get = counts.get
    for v in values:
        scaled = v * inv
        try:
            key = int(round(scaled))
        except (OverflowError, ValueError):
            key = scaled  # keep an out-of-grid symbol instead of crashing
        counts[key] = get(key, 0) + 1
    h = 0.0
    inverse_n = 1.0 / n
    log2 = math.log2
    for cnt in counts.values():
        p = cnt * inverse_n
        h -= p * log2(p)
    return h


class Predict:
    """Adaptive intra-prediction image codec (lossless)."""

    #: Canonical supported mode names, for introspection.
    SUPPORTED_MODES = MODES
    supported_modes = MODES

    def __init__(self, modes):
        self.modes = list(_normalize_modes(modes))
        self._codes = tuple(_MODE_CODES[name] for name in self.modes)

    # ------------------------------------------------------------------
    # internal
    # ------------------------------------------------------------------
    def _analyze(self, image):
        """Return ``(residuals, mode_map)`` for ``(rows, cols, img)``.

        Predictions are taken from the *reconstructed* neighbours (exactly
        what the decoder will hold), so encoding mirrors decoding.  The
        stored residual may be nudged by a few ulps when that makes
        ``residual + prediction`` reproduce the pixel exactly; the residual
        magnitude then changes only at the ulp scale, well below 1e-9.
        """
        rows, cols, img = image
        codes = self._codes
        residuals = [[0.0] * cols for _ in range(rows)]
        mode_map = [[None] * cols for _ in range(rows)]
        recon = [[0.0] * cols for _ in range(rows)]
        for r in range(rows):
            row = img[r]
            crow = recon[r]
            prow = recon[r - 1] if r else None
            res_row = residuals[r]
            mode_row = mode_map[r]
            for c in range(cols):
                x = row[c]
                if c:
                    left = crow[c - 1]
                elif r:
                    left = prow[c]
                else:
                    left = 0.0
                if r:
                    up = prow[c]
                elif c:
                    up = crow[c - 1]
                else:
                    up = 0.0
                if r and c:
                    upper_left = prow[c - 1]
                else:
                    upper_left = left
                predictions = (left, up, upper_left, 0.5 * (left + up))

                # Per-pixel adaptive choice: smallest residual magnitude;
                # ties go to the earliest configured mode.  This is the
                # per-pixel brute-force optimum over the configured modes.
                best_abs = math.inf
                best_res = 0.0
                best_code = codes[0]
                best_pred = predictions[codes[0]]
                for code in codes:
                    p = predictions[code]
                    e = x - p
                    a = e if e >= 0.0 else -e
                    if a < best_abs:
                        best_abs = a
                        best_res = e
                        best_code = code
                        best_pred = p

                # Keep the round trip lossless: the decoder computes
                # ``residual + prediction``, which can round one ulp away
                # from ``x`` at larger magnitudes.  Nudge the stored
                # residual by a few ulps (either direction) when that
                # reconstructs ``x`` exactly; the residual magnitude
                # changes only at the ulp scale, so the selected mode
                # remains the brute-force best.
                reconstructed = best_res + best_pred
                if reconstructed != x:
                    lo = best_res
                    hi = best_res
                    for _ in range(4):
                        lo = math.nextafter(lo, -math.inf)
                        if lo + best_pred == x:
                            best_res, reconstructed = lo, x
                            break
                        hi = math.nextafter(hi, math.inf)
                        if hi + best_pred == x:
                            best_res, reconstructed = hi, x
                            break

                crow[c] = reconstructed
                res_row[c] = best_res
                mode_row[c] = MODES[best_code]
        return residuals, mode_map

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def encode(self, image):
        """Encode *image* to a residual matrix (list of lists of float)."""
        spec = _check_image(image, "image")
        residuals, _ = self._analyze(spec)
        return residuals

    def decode(self, residuals, modes):
        """Reconstruct the image from residuals and a per-pixel mode map."""
        rows, cols, res = _check_image(residuals, "residuals")
        mode_map = _check_mode_map(modes, rows, cols)
        img = [[0.0] * cols for _ in range(rows)]
        for r in range(rows):
            res_row = res[r]
            mode_row = mode_map[r]
            row = img[r]
            prow = img[r - 1] if r else None
            for c in range(cols):
                if c:
                    left = row[c - 1]
                elif r:
                    left = prow[c]
                else:
                    left = 0.0
                if r:
                    up = prow[c]
                elif c:
                    up = row[c - 1]
                else:
                    up = 0.0
                if r and c:
                    upper_left = prow[c - 1]
                else:
                    upper_left = left
                code = _MODE_CODES[mode_row[c]]
                if code == 0:
                    p = left
                elif code == 1:
                    p = up
                elif code == 2:
                    p = upper_left
                else:
                    p = 0.5 * (left + up)
                row[c] = res_row[c] + p
        return img

    def modes_of(self, image):
        """Export the per-pixel mode-selection map (list of lists of str)."""
        spec = _check_image(image, "image")
        _, mode_map = self._analyze(spec)
        return mode_map

    def residual_entropy(self, image):
        """Entropy (bits) of the residual matrix."""
        residuals = self.encode(image)
        flat = [v for row in residuals for v in row]
        return float(_entropy(flat))

    def original_entropy(self, image):
        """Entropy (bits) of the original pixels."""
        _, _, img = _check_image(image, "image")
        flat = [v for row in img for v in row]
        return float(_entropy(flat))

    def entropy(self, image):
        """Alias for :meth:`original_entropy`."""
        return self.original_entropy(image)

    def entropy_gain(self, image):
        """Entropy drop from prediction (original minus residual, bits)."""
        return float(self.original_entropy(image) - self.residual_entropy(image))

    # Convenience aliases -------------------------------------------------
    def export_modes(self, image):
        """Alias for :meth:`modes_of`."""
        return self.modes_of(image)

    def mode_map(self, image):
        """Alias for :meth:`modes_of`."""
        return self.modes_of(image)
