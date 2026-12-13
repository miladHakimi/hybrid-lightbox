import numpy as np

from lightbox.cli import main as cli_main
from lightbox.model import Project
from lightbox.optics import preview_u8
from scripts.make_pirate_reference import build_project, write_project


def test_pirate_reference_preserves_trace_landmarks_and_contrast():
    project = build_project(240)
    assert [layer.name for layer in project.layers] == [
        "Pirate silhouette", "Foreground grass and blackout surround", "Gradient emblem"
    ]
    assert [layer.source_index for layer in project.layers] == [0, 1, 2]
    assert len(project.sources[1].segment_masks) == 2
    assert all(layer.mask.shape == (240, 240) and layer.mask.any() for layer in project.layers)

    pirate, matte, emblem = (layer.mask for layer in project.layers)
    assert emblem[81, 36] and emblem[81, 202]  # Horizontal hat brim.
    assert emblem[188, 118] and matte[204, 118]  # Rounded lower edge and margin.
    assert pirate[126, 109] and not pirate[129, 115]  # Chest scar.
    assert pirate[114, 140] and not pirate[109, 131]  # Opening by the raised arm.
    assert pirate[-1].any()  # The leg supports reach the bottom frame.
    assert np.all(project.sources[2].image[128, 110] > [100, 0, -1])
    assert not project.image[128, 110].any()  # Front silhouette does not bake into diffuser.

    preview = preview_u8(project)
    assert preview[50, 5] < 5  # Black surround.
    assert preview[129, 115] > 60  # Open scar transmits light.
    assert preview[126, 109] < 5  # Opaque figure.
    assert preview[181, 119] > preview[50, 118]  # Warmer lower glow is brighter.


def test_pirate_reference_exports_project_preview_masks_and_stls(tmp_path):
    write_project(build_project(160), tmp_path)
    project_path = tmp_path / "project.hbox"
    assert cli_main(["project-export", str(project_path), "-o", str(tmp_path)]) == 0
    paths = sorted(tmp_path.glob("layer_*.stl"))
    assert len(paths) == 3
    assert all(path.exists() and path.stat().st_size > 84 for path in paths)
    for name in ("project.hbox", "pirate_reference.png", "backlit_preview.png",
                 "layer_1_mask.png", "layer_2_mask.png", "layer_3_mask.png"):
        assert (tmp_path / name).exists()
    loaded = Project.load(project_path)
    assert [layer.source_index for layer in loaded.layers] == [0, 1, 2]
    assert all(np.array_equal(loaded.output_mask(i), layer.mask)
               for i, layer in enumerate(loaded.layers))
