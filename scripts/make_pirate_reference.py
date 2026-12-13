"""Trace the pirate reference and build an editable, three-plate lightbox."""

from __future__ import annotations

import argparse
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

from lightbox.cli import export
from lightbox.model import Layer, LayerMode, Material, Project, SourceImage


CANVAS_SIZE = 480
TRACE_SIZE = 1200

# Coordinates are hand-traced against the displayed square reference.
EMBLEM = """
M 341 252 C 396 169 489 115 596 115 C 703 115 795 169 848 252
L 926 177 C 890 129 936 61 986 69 C 1025 71 1051 105 1051 140
C 1090 142 1118 171 1118 209 C 1120 270 1053 300 1004 263
L 893 371 L 892 376 H 1010 C 1051 376 1052 435 1010 435 H 893
C 882 518 836 598 765 648 L 910 786
C 964 748 1015 781 1025 826 C 1035 870 1006 902 967 910
C 966 953 929 983 887 977 C 832 971 809 919 832 870 L 781 822
C 763 916 694 974 595 976 C 496 974 425 919 406 820 L 353 868
C 379 916 354 964 310 976 C 263 990 227 954 222 911
C 184 910 158 886 157 842 C 156 786 217 746 274 785 L 423 647
C 354 598 313 522 301 438 H 185 C 146 438 145 376 184 376
H 300 L 300 372 L 184 261 C 140 295 70 269 70 208
C 70 169 99 141 138 138 C 136 103 165 67 204 66
C 257 64 292 119 267 174 Z
"""

PIRATE = """
M 612 474 C 597 470 574 483 559 491 C 547 502 543 511 528 516
C 511 526 523 545 537 554 C 548 562 565 568 569 578 L 569 592
C 552 601 535 602 529 622 C 523 651 525 671 511 691
C 504 701 494 705 485 713 L 492 725 C 481 746 466 775 463 791
C 470 799 483 804 494 804 C 500 797 487 776 499 761
L 518 733 L 524 742 Q 533 741 537 749
C 523 785 506 831 496 867 C 490 883 500 893 512 899
L 490 1005 L 532 1011 L 542 908 C 553 903 571 896 573 882
C 576 858 584 823 590 805 Q 594 797 598 807
L 628 898 C 633 910 640 913 650 910 L 676 1009 L 727 1000
L 682 895 C 704 886 697 868 680 845
C 696 845 709 847 725 861 L 738 850 L 746 843
Q 730 839 718 822 C 696 789 678 773 659 751 L 665 744
C 644 712 630 675 642 641 Q 651 614 673 606
C 691 600 711 594 727 584 Q 719 555 706 532
Q 700 544 689 532 C 673 516 666 500 644 489 Z
"""

# Open shapes are the bent arm, chest scar, and gaps by the sleeve and sash.
PIRATE_OPENINGS = (
    "M 622 501 C 635 508 651 512 658 524 L 675 555 L 667 561 L 680 569 "
    "C 663 575 638 574 621 579 L 605 583 Q 589 586 600 573 "
    "C 610 566 630 567 643 553 C 659 535 637 525 622 501 Z",
    "M 551 626 L 576 634 L 606 614 L 587 639 L 592 650 L 607 664 "
    "L 580 655 L 561 678 L 569 653 L 568 642 Z",
    "M 546 692 Q 543 709 535 714 Q 536 705 546 692 Z",
    "M 657 766 Q 682 791 705 840 L 700 838 Q 675 801 657 771 Z",
)

GROUND = """
M 0 813 L 158 815 Q 183 784 200 789 L 218 841 L 236 843 L 251 883
L 270 888 L 281 916 L 301 924 L 325 927 L 343 918 L 365 943
L 413 943 L 447 954 L 487 956 L 515 966 L 553 962 L 570 969
L 614 969 L 639 959 L 657 961 L 677 946 L 704 949 L 732 936
L 764 929 L 790 946 L 819 934 L 847 922 L 864 941 L 876 958
L 888 965 L 899 938 L 915 940 L 934 916 L 949 909 L 963 888
L 984 877 L 998 855 L 1012 852 L 1030 823 L 1200 821 V 1200 H 0 Z
"""


def _mask(size: int, paths: tuple[str, ...]) -> np.ndarray:
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {TRACE_SIZE} {TRACE_SIZE}">'
    svg += "".join(f'<path d="{path}"/>' for path in paths) + "</svg>"
    renderer = QSvgRenderer(svg.encode())
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter)
    painter.end()
    argb = np.frombuffer(image.constBits(), dtype=np.uint32).reshape(size, size)
    return (argb >> 24) >= 128


def _grass_blades() -> tuple[str, ...]:
    rng = Random(113)
    # Grass appears in three clusters where the underlying emblem is visible.
    anchors = (
        (201, 809), (224, 842), (246, 870), (275, 907), (301, 926),
        (326, 929), (349, 933), (548, 972), (585, 974), (623, 973),
        (651, 961), (835, 927), (858, 938), (897, 952), (920, 939),
        (946, 925), (968, 903), (988, 883), (1007, 864), (1024, 855),
    )
    blades = []
    for x, y in anchors:
        for _ in range(3):
            base = x + rng.randint(-9, 9)
            height = rng.randint(12, 43)
            width = rng.randint(5, 12)
            lean = rng.randint(-12, 22)
            blades.append(
                f"M {base - width} {y + 16} Q {base - width // 2} {y} "
                f"{base + lean} {y - height} Q {base + width} {y - 4} "
                f"{base + width} {y + 16} Z"
            )
    blades.extend((
        "M 198 825 Q 203 807 214 777 Q 202 792 188 797 L 189 819 Z",
        "M 900 951 Q 891 939 896 904 Q 907 917 909 950 Z",
        "M 1003 876 Q 1003 850 1010 830 Q 1019 844 1013 879 Z",
    ))
    return tuple(blades)


def make_masks(size: int = CANVAS_SIZE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    emblem = _mask(size, (EMBLEM,))
    pirate = _mask(size, (PIRATE,)) & ~_mask(size, PIRATE_OPENINGS)
    # Connect both legs to the frame below the visible artwork.
    pirate |= _mask(size, ("M 488 991 H 537 V 1200 H 478 Z",
                            "M 670 991 H 724 L 744 1200 H 682 Z"))
    grass = _mask(size, (GROUND, *_grass_blades()))
    return emblem, grass, pirate


def build_project(size: int = CANVAS_SIZE) -> Project:
    emblem, grass, pirate = make_masks(size)
    matte = grass | ~emblem
    rows = np.linspace(0, TRACE_SIZE, size)
    stops = (0, 350, 600, 710, 850, 970, TRACE_SIZE)
    rgb = np.array([(179, 0, 0), (181, 0, 0), (201, 2, 0),
                    (208, 36, 0), (226, 100, 1), (241, 153, 3), (242, 154, 3)])
    gradient = np.column_stack([np.interp(rows, stops, channel) for channel in rgb.T])
    glow = np.broadcast_to(gradient[:, None, :], (size, size, 3)).astype(np.uint8).copy()
    artwork = np.where((matte | pirate)[..., None], 0, glow)
    layers = [
        Layer("Pirate silhouette", pirate, LayerMode.SILHOUETTE, Material(2.6, 2.6, 2.6)),
        Layer("Foreground grass and blackout surround", matte, LayerMode.SILHOUETTE,
              Material(2.6, 2.6, 2.6), source_index=1),
        Layer("Gradient emblem", emblem, LayerMode.LITHOPHANE,
              Material(.55, 2.7, .43), source_index=2),
    ]
    sources = [
        SourceImage("Reconstructed artwork", artwork, [pirate.copy()]),
        SourceImage("Foreground grass and surround", np.repeat(matte[..., None], 3, axis=2)
                    .astype(np.uint8) * 255, [grass.copy(), ~emblem]),
        SourceImage("Unobstructed emblem gradient", glow, [emblem.copy()]),
    ]
    return Project(artwork, layers, width_mm=160, spacing_mm=7, mesh_resolution_mm=.35,
                   structure_mode="hidden_bridges", frame_width_mm=1.2,
                   frame_thickness_mm=3.0, print_smoothing_mm=.28, sources=sources)


def write_project(project: Project, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(project.sources[0].image).save(output / "pirate_reference.png")
    project.save(output / "project.hbox")


def make_pirate_lightbox(output: Path, size: int = CANVAS_SIZE) -> list[Path]:
    project = build_project(size)
    write_project(project, output)
    return export(project, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=Path("pirate_lightbox"))
    parser.add_argument("--size", type=int, default=CANVAS_SIZE)
    parser.add_argument("--project-only", action="store_true", help="save without exporting STLs")
    args = parser.parse_args()
    if args.size < 128:
        parser.error("--size must be at least 128")
    if args.project_only:
        write_project(build_project(args.size), args.output)
    else:
        make_pirate_lightbox(args.output, args.size)
    print(args.output / "project.hbox")


if __name__ == "__main__":
    main()
