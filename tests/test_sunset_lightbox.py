import numpy as np
from PIL import Image

from lightbox.cli import main as cli_main
from lightbox.model import Project
from lightbox.optics import preview_u8
from scripts.make_sunset_lightbox import DOWNLOAD_CROP, build_project, registered_image


def _sample_art() -> np.ndarray:
    image = np.zeros((322, 184, 3), dtype=np.uint8)
    image[50:270, 20:163] = [246, 181, 65]
    image[167:219, 39:139] = [255, 247, 183]  # Sun behind ship.
    image[174:217, 69:113] = [125, 29, 11]
    image[145:148, 49:53] = 0  # A bird remains part of the rear relief.
    image[97:109, 118:129] = 0  # The enclosed gap under the raised arm.
    image[250:, 90:95] = 0  # Crew silhouette meets the lower shoreline.
    return image


def test_register_crops_extra_black_space_from_wallpaper(tmp_path):
    wallpaper = Image.new("RGB", (1290, 2796))
    wallpaper.paste((200, 110, 30), DOWNLOAD_CROP)
    path = tmp_path / "wallpaper.png"
    wallpaper.save(path)
    registered = registered_image(path, 184)
    assert registered.shape == (322, 184, 3)
    assert np.all(registered == [200, 110, 30])


def test_reference_separates_ship_crew_and_sun_without_a_dark_duplicate():
    image = _sample_art()
    project = build_project(image)
    assert project.layers[0].mask[254, 92]
    assert project.layers[0].mask[103, 123]
    assert not project.layers[0].mask[146, 51]
    assert project.layers[1].mask[190, 90]
    assert not project.layers[1].mask[190, 59]
    assert not project.layers[1].output_additions.any()
    assert np.array_equal(project.sources[2].image[190, 90], [255, 247, 183])
    assert np.array_equal(project.sources[2].image[236, 92], image[236, 92])
    preview = preview_u8(project)
    assert preview[190, 59] > preview[190, 90] > preview[254, 92]


def test_project_exports_three_registered_plates_through_cli(tmp_path):
    project = build_project(_sample_art())
    path = tmp_path / "sunset.hbox"
    project.save(path)
    output = tmp_path / "export"
    assert cli_main(["project-export", str(path), "-o", str(output)]) == 0
    assert len(list(output.glob("layer_*.stl"))) == 3
    restored = Project.load(output / "project.hbox")
    assert restored.structure_mode == "backing"
    assert [layer.source_index for layer in restored.layers] == [0, 1, 2]
    for index in range(3):
        assert np.array_equal(restored.output_mask(index), project.output_mask(index))
        with Image.open(output / f"layer_{index + 1}_structure.png") as structure:
            assert np.asarray(structure).all()
    with Image.open(output / "backlit_preview.png") as preview:
        assert preview.size == (184, 322)
