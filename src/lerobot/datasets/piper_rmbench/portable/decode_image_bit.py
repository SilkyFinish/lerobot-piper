"""RMBench decoder interface for Piper HDF5, which stores RGB directly."""

import numpy as np


def decode_image_bit(value):
    rgb = np.asarray(value)
    if rgb.shape != (240, 320, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Expected RGB uint8 [240,320,3], got {rgb.shape} {rgb.dtype}")
    return rgb
