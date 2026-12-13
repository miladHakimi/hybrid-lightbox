import numpy as np

from lightbox.view import print_detail_preview


def test_print_detail_flags_narrow_material_and_gaps_at_output_scale():
    mask = np.zeros((20, 25), dtype=bool)
    mask[3:16, 3:18] = True
    mask[6:13, 7] = False
    mask[6:13, 11:15] = False
    mask[7:13, 21] = True
    original = mask.copy()

    preview = print_detail_preview(mask, 0.2, 0.4)
    assert tuple(preview[9, 7]) == (75, 220, 255)
    assert tuple(preview[9, 21]) == (255, 163, 64)
    assert tuple(preview[9, 12]) == tuple(preview[9, 0]) == (18, 21, 27)
    assert tuple(preview[9, 9]) == (118, 124, 145)

    larger_print = print_detail_preview(mask, 0.4, 0.4)
    assert tuple(larger_print[9, 7]) == (18, 21, 27)
    assert tuple(larger_print[9, 21]) == (118, 124, 145)
    np.testing.assert_array_equal(mask, original)
