"""Reading frames the way COLMAP does.

Phone photos are often stored sideways with an EXIF orientation tag ("turn 90°"). COLMAP 4.2.1 ignores the tag and
uses the stored pixels (verified: a 4000×3000 photo tagged orientation 6 becomes a 4000×3000 camera), and so does
Blender's image loader (the Viewer). OpenCV's `imread` applies the tag by default, which would hand workers
images of a different size and orientation than COLMAP's cameras. Every worker reads raw frames through
`read_image`, so pixels always match COLMAP. Stored orientation also keeps all photos of one phone the same size,
so one camera per capture holds however the phone was held.
"""

from __future__ import annotations

import cv2
import numpy as np


def read_image(path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """cv2.imread with the pixels as stored (EXIF orientation ignored, as COLMAP does). None if unreadable."""
    return cv2.imread(str(path), flags | cv2.IMREAD_IGNORE_ORIENTATION)
