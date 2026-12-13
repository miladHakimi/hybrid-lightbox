"""Fast, local color simplification for printable image layers."""

import numpy as np
from PIL import Image, ImageFilter


def split_color_layers(rgb: np.ndarray, layer_count: int) -> list[np.ndarray]:
    """Quantize colors and return cumulative front-to-back material masks.

    Darker colors are placed toward the front. Each rear sheet includes the
    regions in front of it, matching the project's overlapping starter masks.
    """
    image = np.asarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image")
    if layer_count < 1:
        raise ValueError("At least one layer is required")
    if layer_count == 1:
        return [np.ones(image.shape[:2], dtype=bool)]
    # Median filtering removes isolated camera noise before color grouping.
    source = Image.fromarray(image, "RGB").filter(ImageFilter.MedianFilter(3))
    quantized = source.quantize(colors=layer_count, method=Image.Quantize.MEDIANCUT)
    indices = np.asarray(quantized)
    palette = np.asarray(quantized.getpalette(), dtype=np.uint8).reshape(-1, 3)
    used = np.unique(indices)
    ordered = sorted(used, key=lambda i: (float(palette[i] @ np.array([.2126, .7152, .0722])), int(i)))
    ranks = np.zeros(256, dtype=np.int16)
    for rank, index in enumerate(ordered):
        ranks[index] = rank
    labels = ranks[indices]
    return [labels <= i for i in range(layer_count - 1)] + [np.ones(indices.shape, dtype=bool)]
