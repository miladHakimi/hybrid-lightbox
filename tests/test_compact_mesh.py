"""Regression checks for compact, conforming STL surfaces."""
from collections import Counter

import numpy as np

from lightbox.geometry import is_watertight, voxel_surface


def assert_closed(triangles):
    assert is_watertight(triangles)
    a, b, c = triangles.transpose(1, 0, 2)
    assert np.all(np.linalg.norm(np.cross(b-a, c-a), axis=1) > 0)
    # Every edge must have exactly one neighbor travelling the other way.
    edges = Counter((tuple(face[i]), tuple(face[(i+1) % 3]))
                    for face in triangles for i in range(3))
    assert all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items())


def volume(triangles):
    a, b, c = triangles.astype(float).transpose(1, 0, 2)
    return np.einsum("ij,ij->", a, np.cross(b, c)) / 6


def test_uniform_plate_is_twelve_triangles_at_any_resolution():
    for n in (1, 128):
        mask = np.ones((n, 2*n), bool)
        triangles = voxel_surface(mask, np.full(mask.shape, 1.5), 10 / n)
        assert len(triangles) == 12
        assert_closed(triangles)
        assert np.isclose(volume(triangles), 20 * 10 * 1.5)


def test_holes_and_one_pixel_branches_keep_exact_area_and_edges():
    mask = np.zeros((96, 100), bool)
    mask[10:90, 4:70] = True
    mask[13:70, 10:25] = False
    mask[20:80, 29:30] = False
    mask[30, 70:91] = True
    mask[25:35, 90:99] = True
    triangles = voxel_surface(mask, np.where(mask, .5, 0), .25)
    assert_closed(triangles)
    assert np.isclose(volume(triangles), mask.sum() * .25**2 * .5)
    assert len(triangles) < mask.sum() // 5
    # Vertical faces must follow every outer and inner outline.
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    wall_area = np.linalg.norm(normals[normals[:, 2] == 0], axis=1).sum()/2
    perimeter = sum(np.diff(mask, axis=i, prepend=False, append=False).sum() for i in (0, 1))
    assert np.isclose(wall_area, perimeter * .25 * .5)


def test_adaptive_relief_preserves_sample_heights_and_diagonals():
    mask = np.ones((50, 64), bool)
    heights = np.ones(mask.shape, np.float32)
    heights[10:20, 10:21] = 2
    heights[12, 12] = 3
    triangles = voxel_surface(mask, heights, 1)
    assert_closed(triangles)
    assert len(triangles) < mask.sum()
    # Around the raised pixel the four incident height samples average to 2.25.
    vertices = set(map(tuple, triangles.reshape(-1, 3)))
    for x in (12, 13):
        for y in (37, 38):
            assert (x, y, 2.25) in vertices
    assert (10, 40, 1.25) in vertices
    assert (11, 39, 2) in vertices
    assert (10, 39, 1.5) in vertices
    assert (11, 40, 1.5) in vertices
    # The original relief triangulation uses the lower-left to upper-right diagonal.
    assert any((10, 39, 1.5) in face and (11, 40, 1.5) in face
               for face in (set(map(tuple, tri)) for tri in triangles))


def test_corner_only_contacts_do_not_create_nonmanifold_edges():
    for mask in (np.eye(4, dtype=bool), np.fliplr(np.eye(4, dtype=bool))):
        triangles = voxel_surface(mask, mask.astype(float), .12)
        assert_closed(triangles)
        assert np.isclose(volume(triangles), mask.sum() * .12**2, rtol=.002)


def test_empty_mask_has_no_faces():
    mask = np.zeros((10, 12), bool)
    assert voxel_surface(mask, np.zeros_like(mask, float), 1).shape == (0, 3, 3)
