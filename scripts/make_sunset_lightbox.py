"""Build a relief lightbox from the registered pirate sunset artwork."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from lightbox.geometry import connected_components
from lightbox.model import Layer, LayerMode, Material, Project, SourceImage


REFERENCE_SIZE = (736, 1290)
# The 1290 × 2796 download has extra black space above and below the upload.
DOWNLOAD_CROP = (0, 249, 1290, 2510)
SHIP_SEARCH_AREA = (
    (161, 797), (183, 766), (217, 749), (224, 690), (263, 650),
    (269, 610), (295, 610), (303, 643), (376, 612), (380, 588),
    (452, 591), (453, 635), (489, 622), (508, 721), (493, 763),
    (488, 799), (489, 859), (467, 875), (176, 875),
)
ARM_WINDOW = (
    (400, 419), (459, 347), (509, 352), (567, 395),
    (549, 438), (479, 462), (411, 460),
)


def registered_image(path: Path, width: int) -> np.ndarray:
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    if image.size == (1290, 2796):
        image = image.crop(DOWNLOAD_CROP)
    elif abs(image.width / image.height - REFERENCE_SIZE[0] / REFERENCE_SIZE[1]) > .015:
        raise ValueError("Expected the registered portrait artwork or its 1290 × 2796 download")
    height = round(width * REFERENCE_SIZE[1] / REFERENCE_SIZE[0])
    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))


def _polygon(shape: tuple[int, int], points: tuple[tuple[int, int], ...]) -> np.ndarray:
    height, width = shape
    mask = Image.new("L", (width, height))
    ImageDraw.Draw(mask).polygon([(round(x * width / REFERENCE_SIZE[0]),
                                   round(y * height / REFERENCE_SIZE[1]))
                                  for x, y in points], fill=255)
    return np.asarray(mask) > 0


def _border_connected(mask: np.ndarray) -> np.ndarray:
    result = np.zeros_like(mask)
    height, width = mask.shape
    for component in connected_components(mask):
        y, x = component.T
        if ((x == 0) | (y == 0) | (x == width - 1) | (y == height - 1)).any():
            result[y, x] = True
    return result


def _ship_mask(image: np.ndarray) -> np.ndarray:
    red, green, _ = image.transpose(2, 0, 1)
    search = _polygon(red.shape, SHIP_SEARCH_AREA)
    # The illuminated sun is pale. The sails, rigging and lion are red-brown.
    candidate = search & ((red < 169) | ((red < 232) & (green < 109)))
    closed = Image.fromarray(candidate).convert("L").filter(
        ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    return search & (np.asarray(closed) > 127)


def _rear_source(image: np.ndarray, ship: np.ndarray) -> np.ndarray:
    # Restore the sun and sky under the ship so its independent relief can
    # move without leaving a second dark ship in the rear image.
    height, width = ship.shape
    y, x = np.ogrid[:height, :width]
    x = x * REFERENCE_SIZE[0] / width
    y = y * REFERENCE_SIZE[1] / height
    sun = ((x - 343) ** 2 + (y - 826) ** 2 <= 192 ** 2) & (y < 875)
    fill = np.where(sun[..., None], [255, 247, 183], [245, 175, 61])
    return np.where(ship[..., None], fill, image).astype(np.uint8)


def build_project(image: np.ndarray, width_mm: float = 125) -> Project:
    darkest = image.max(axis=2)
    black = darkest < 48
    foreground = _border_connected(black) | (black & _polygon(black.shape, ARM_WINDOW))
    ship = _ship_mask(image) & ~foreground
    rear = _rear_source(image, ship)
    layers = [
        Layer("Crew, shoreline and outer silhouette", foreground, LayerMode.SILHOUETTE,
              Material(2.9, 2.9, 1.15)),
        Layer("Thousand Sunny ship", ship, LayerMode.LITHOPHANE,
              Material(.55, 2.65, .64), source_index=1),
        Layer("Straw hat, sky, sun and water", np.ones_like(foreground), LayerMode.LITHOPHANE,
              Material(.48, 2.9, .55), source_index=2),
    ]
    sources = [
        SourceImage("Registered reference artwork", image, [foreground.copy()]),
        SourceImage("Ship artwork", image.copy(), [ship.copy()]),
        SourceImage("Sunset with ship area restored", rear),
    ]
    # Continuous translucent plates carry the rope rigging and the enclosed
    # arm cutout without adding visible connector bars through the sky.
    return Project(image, layers, width_mm=width_mm, spacing_mm=6, mesh_resolution_mm=.44,
                   structure_mode="backing", backing_thickness_mm=.45,
                   frame_width_mm=1.2, frame_thickness_mm=3.0,
                   print_smoothing_mm=.25, sources=sources)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--width", type=float, default=125, help="plate width in millimetres")
    parser.add_argument("--pixels", type=int, default=384, help="project image width")
    args = parser.parse_args()
    if args.width <= 0 or args.pixels < 128:
        parser.error("width must be positive and image width must be at least 128 pixels")
    image = registered_image(args.image, args.pixels)
    project = build_project(image, args.width)
    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(args.output / "source_registered.png")
    project.save(args.output / "project.hbox")


if __name__ == "__main__":
    main()
