import numpy as np
import pytest

from lightbox.fast_layers import split_color_layers


def test_split_color_layers_orders_three_flat_colors_and_builds_cumulative_sheets():
    image = np.zeros((9, 27, 3), dtype=np.uint8)
    image[:, 9:18] = 120
    image[:, 18:] = 240

    front, middle, back = split_color_layers(image, 3)

    assert front[:, :9].all() and not front[:, 9:].any()
    assert middle[:, :18].all() and not middle[:, 18:].any()
    assert back.all()


def test_split_color_layers_has_one_full_sheet_and_rejects_invalid_count():
    image = np.zeros((5, 5, 3), dtype=np.uint8)
    assert split_color_layers(image, 1)[0].all()
    with pytest.raises(ValueError):
        split_color_layers(image, 0)
