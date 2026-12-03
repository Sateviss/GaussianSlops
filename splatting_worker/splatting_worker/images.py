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


def frame_ext(settings: dict) -> str:
    """File extension of frames a node writes: its Format setting (JPEG unless "PNG")."""
    return ".png" if settings.get("image_format") == "PNG" else ".jpg"


def write_image(path, img: np.ndarray, settings: dict, exif: bytes | None = None) -> bool:
    """Write a frame in the node's Format: JPEG at its quality, or lossless PNG (COLMAP 4.2.1 can't read WebP).
    With `exif` (raw EXIF bytes) Pillow writes it, since OpenCV writes no EXIF."""
    png = str(path).lower().endswith(".png")
    if exif is not None:
        from PIL import Image

        rgb = Image.fromarray(np.ascontiguousarray(img[..., ::-1]) if img.ndim == 3 else img)
        if png:
            rgb.save(path, format="PNG", compress_level=3, exif=exif)
        else:
            rgb.save(path, format="JPEG", quality=int(settings.get("jpeg_quality", 95)), exif=exif)
        return True
    if png:
        return cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, int(settings.get("jpeg_quality", 95))])
