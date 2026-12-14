"""Make the figures in docs/negative_holes.md. The first shows the holes of a flood
floor, and which of their pixels ``convolve_first_fill_holes_negative_clip`` leaves
unfilled. The second shows how negative the pixels of the holes are. They are made
from an image that is not part of the repository: the round 2 image of beam 23 of
SB70271, an EMU field in the Galactic plane, masked with the settings of the round
that followed. From the root of the repository run:

    uv run --with matplotlib python docs/scripts/hole_pixels_figure.py <image.fits>

which writes a light and a dark version of each figure to docs/_static, one for each
of the furo themes, and logs the numbers quoted in docs/negative_holes.md.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from astropy.io import fits
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, SymLogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import binary_fill_holes, label

from eye_patch.convolve import (
    _leave_negative_holes_unfilled,
    _median_absolute_deviation_std,
    convolve_image_by_scale,
)
from eye_patch.logging import logger
from eye_patch.mac import minimum_absolute_clip_threshold
from eye_patch.options import MaskingOptions

OUTPUT_DIR = Path(__file__).parent.parent / "_static"

# Surfaces of the furo themes, as in negative_holes_figure.py. The smoothed image is
# drawn from the negative colour, through the neutral one at zero, to the positive.
# A hole pixel that is left unfilled has the negative colour
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#0b0b0b",
        "secondary": "#52514e",
        "axis": "#c3c2b7",
        "mask": "#898781",
        "filled": "#52514e",
        "negative": "#2a78d6",
        "neutral": "#e1e0d9",
        "positive": "#eb6834",
    },
    "dark": {
        "surface": "#131416",
        "ink": "#f0efec",
        "secondary": "#c3c2b7",
        "axis": "#383835",
        "mask": "#898781",
        "filled": "#c3c2b7",
        "negative": "#3987e5",
        "neutral": "#383835",
        "positive": "#d95926",
    },
}

# The scale of the figures, and the scales and clips of the table
SCALE = 8
NEGATIVE_CLIP = 3.0
TABLE_SCALES = (8, 16, 32, 64)
TABLE_CLIPS = (2.0, 3.0, 4.0, 5.0)
# The negative bowl of negative_holes_figure.py, as (row, column), and half the width
# of the cutout around it. The pixels are 2.25 arcseconds, so it is 22.5 arcminutes
CENTRE = (3525, 2600)
HALF_WIDTH = 300
# The smoothed image is drawn out to this many times its noise: linearly within the
# negative clip either side of zero, and logarithmically beyond it
STRETCH = 100.0
# Pixel values are counted in bins of 0.1 times the noise of the smoothed image
BIN_EDGES = np.linspace(-14.0, 8.0, 221)
BIN_CENTRES = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])
MASKING = MaskingOptions(
    convolve_first=True,
    seed_clip=1.0125,
    flood_clip=0.025,
    mac_box_size=200,
    mac_adaptive_max_depth=2,
    mac_adaptive_skew_delta=0.2,
    beam_shape_erode_minimum_response=0.75,
)

# Line widths in points, which are about 2 and 1 screen pixels at the docs width
LINE_WIDTH = 1.44
HAIRLINE_WIDTH = 0.72


class ScaleHoles(NamedTuple):
    """The flood floor of a scale and its holes, as the masking forms them"""

    floor: np.ndarray
    """The pixels above the flood clip"""
    holes: np.ndarray
    """The pixels that filling the holes of the floor adds to it"""
    significance: np.ndarray
    """The image smoothed to the scale, in units of its noise outside the floor"""


def find_holes(image: np.ndarray, scale: int) -> ScaleHoles:
    """Follow the masking of a scale as far as the holes of its flood floor"""
    filtered = convolve_image_by_scale(image_data=image, scale=scale)
    threshold = minimum_absolute_clip_threshold(
        image=filtered,
        box_size=MASKING.mac_box_size + scale,
        adaptive_max_depth=MASKING.mac_adaptive_max_depth,
        adaptive_box_step=MASKING.mac_adaptive_step_factor,
        adaptive_skew_delta=MASKING.mac_adaptive_skew_delta,
    )
    floor = filtered > threshold * MASKING.flood_clip
    holes = binary_fill_holes(input=floor) & ~floor

    smoothed = convolve_image_by_scale(image_data=image, scale=scale, open_filter=False)
    noise = _median_absolute_deviation_std(values=smoothed[~floor & (image != 0)])
    return ScaleHoles(floor=floor, holes=holes, significance=smoothed / noise)


def _counts(values: np.ndarray) -> np.ndarray:
    counts = np.histogram(values, bins=BIN_EDGES)[0].astype(np.float64)
    return counts / counts.max()


def measure(image_path: Path) -> dict[str, np.ndarray]:
    """The cutouts and the pixel counts of the figures. The numbers of the text and
    of the table are logged along the way."""
    image = np.squeeze(fits.getdata(image_path)).astype(np.float32)

    results = {}
    for scale in TABLE_SCALES:
        found = find_holes(image=image, scale=scale)
        in_holes = found.significance[found.holes]
        shares = ", ".join(
            f"{clip:g}: {100 * np.mean(in_holes < -clip):.0f}%" for clip in TABLE_CLIPS
        )
        logger.info(
            f"{scale=}: share of the hole pixels left unfilled at a clip of {shares}"
        )
        if scale != SCALE:
            continue

        # What the masking leaves unfilled, to be sure that the figure matches it
        kept = _leave_negative_holes_unfilled(
            base_image=image,
            scale=scale,
            flood_floor=found.floor,
            filled_floor=found.floor | found.holes,
            negative_clip=NEGATIVE_CLIP,
        )
        unfilled = found.holes & ~kept
        assert np.array_equal(
            unfilled, found.holes & (found.significance < -NEGATIVE_CLIP)
        )

        labels, number = label(found.holes)
        sizes = np.bincount(labels.ravel())[1:]
        negative = np.unique(labels[unfilled]).size
        logger.info(
            f"{scale=}: {number} holes of a median of {np.median(sizes):.0f} pixels, "
            f"which are {100 * found.holes.sum() / (found.floor | found.holes).sum():.1f}% of the filled floor. "
            f"{negative} of them hold a pixel below a clip of {NEGATIVE_CLIP:g}, "
            f"and those pixels are {100 * unfilled.sum() / found.holes.sum():.0f}% of the hole pixels"
        )

        cutout = tuple(
            slice(centre - HALF_WIDTH, centre + HALF_WIDTH) for centre in CENTRE
        )
        # 0 is outside the floor, 1 the floor, 2 a filled hole and 3 an unfilled pixel
        kinds = found.floor.astype(np.int8)
        kinds[found.holes] = 2
        kinds[unfilled] = 3
        results = {
            "significance": found.significance[cutout],
            "floor": found.floor[cutout],
            "kinds": kinds[cutout],
            "holes": _counts(in_holes),
            "sky": _counts(
                found.significance[~found.floor & ~found.holes & (image != 0)]
            ),
            "unfilled_share": unfilled.sum() / found.holes.sum(),
        }
    return results


def plot_kinds(
    results: dict[str, np.ndarray], colours: dict[str, str], path: Path
) -> None:
    """Plot the smoothed image beside the flood floor, and the holes of the floor
    coloured by whether they are filled"""
    fig = Figure(
        figsize=(7.5, 3.25), facecolor=colours["surface"], layout="constrained"
    )
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 0.045))
    axes = [fig.add_subplot(grid[0, column]) for column in range(3)]
    for ax, title in zip(
        axes,
        (f"Image smoothed to a scale of {SCALE}", "Flood floor", "Holes of the floor"),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=10, color=colours["ink"])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(colours["axis"])
            spine.set_linewidth(HAIRLINE_WIDTH)

    brightness = axes[0].imshow(
        results["significance"],
        origin="lower",
        cmap=LinearSegmentedColormap.from_list(
            "emission", [colours["negative"], colours["neutral"], colours["positive"]]
        ),
        norm=SymLogNorm(linthresh=NEGATIVE_CLIP, vmin=-STRETCH, vmax=STRETCH),
        interpolation="nearest",
    )
    axes[1].imshow(
        results["floor"],
        origin="lower",
        cmap=ListedColormap([colours["surface"], colours["mask"]]),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    axes[2].imshow(
        results["kinds"],
        origin="lower",
        cmap=ListedColormap(
            [
                colours["surface"],
                colours["mask"],
                colours["filled"],
                colours["negative"],
            ]
        ),
        vmin=0,
        vmax=3,
        interpolation="nearest",
    )

    colourbar = fig.colorbar(
        brightness,
        cax=fig.add_subplot(grid[1, 0]),
        orientation="horizontal",
        ticks=[-STRETCH, -10, 0, 10, STRETCH],
        format=lambda value, _: f"{value:g}".replace("-", "\N{MINUS SIGN}"),
    )
    colourbar.minorticks_off()
    colourbar.outline.set_visible(False)
    colourbar.ax.tick_params(colors=colours["secondary"], labelsize=9, length=0)
    colourbar.set_label(
        r"Smoothed image (noise $\sigma$)", fontsize=9, color=colours["secondary"]
    )

    legend_ax = fig.add_subplot(grid[1, 1:])
    legend_ax.axis("off")
    legend_ax.legend(
        handles=[
            Patch(facecolor=colours["mask"], label="Flood floor"),
            Patch(facecolor=colours["filled"], label="Hole pixel, filled"),
            Patch(facecolor=colours["negative"], label="Hole pixel, left unfilled"),
        ],
        loc="upper center",
        ncols=3,
        frameon=False,
        fontsize=9,
        labelcolor=colours["ink"],
    )
    fig.savefig(path, dpi=200, facecolor=colours["surface"])


def plot_values(
    results: dict[str, np.ndarray], colours: dict[str, str], path: Path
) -> None:
    """Plot how negative the pixels of the holes are in the smoothed image, beside
    the sky that is outside the filled floor"""
    fig = Figure(figsize=(7.5, 2.9), facecolor=colours["surface"], layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor(colours["surface"])
    ax.set_yticks([])
    ax.tick_params(colors=colours["secondary"], labelsize=9, length=0)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(colours["axis"])
    ax.spines["bottom"].set_linewidth(HAIRLINE_WIDTH)

    below = BIN_CENTRES < -NEGATIVE_CLIP
    ax.fill_between(
        BIN_CENTRES,
        results["holes"],
        where=below,
        color=colours["negative"],
        linewidth=0,
        step="mid",
    )
    ax.fill_between(
        BIN_CENTRES,
        results["holes"],
        where=~below,
        color=colours["filled"],
        linewidth=0,
        step="mid",
    )
    # A ring in the colour of the surface keeps the line clear of the counts under
    # it. It is left off along the baseline, where it would hide the tail of the holes
    ax.plot(
        BIN_CENTRES,
        np.where(results["sky"] > 0.05, results["sky"], np.nan),
        color=colours["surface"],
        linewidth=LINE_WIDTH + 2 * HAIRLINE_WIDTH,
    )
    ax.plot(BIN_CENTRES, results["sky"], color=colours["ink"], linewidth=LINE_WIDTH)
    ax.plot(
        [-NEGATIVE_CLIP] * 2,
        [0.0, 1.0],
        color=colours["ink"],
        linewidth=HAIRLINE_WIDTH,
        linestyle=(0, (4, 3)),
    )

    share = 100 * float(results["unfilled_share"])
    ax.text(
        -NEGATIVE_CLIP - 0.25,
        0.6,
        f"Left unfilled:\n{share:.0f}% of the hole pixels",
        ha="right",
        va="center",
        fontsize=9,
        color=colours["ink"],
    )
    ax.text(
        2.3,
        0.6,
        f"Filled:\n{100 - share:.0f}% of the hole pixels",
        ha="left",
        va="center",
        fontsize=9,
        color=colours["ink"],
    )
    ax.set_ylim(0.0, 1.08)
    ax.set_xlim(-13.0, 7.0)
    ax.set_xticks(np.arange(-12, 7, 3))
    ax.set_xlabel(
        f"Pixel value of the image smoothed to a scale of {SCALE}, in units of its noise",
        fontsize=9,
        color=colours["secondary"],
    )
    fig.legend(
        handles=[
            Patch(facecolor=colours["filled"], label="Pixels of the holes"),
            Line2D(
                [],
                [],
                color=colours["ink"],
                linewidth=LINE_WIDTH,
                label="Sky outside the floor and its holes",
            ),
            Line2D(
                [],
                [],
                color=colours["ink"],
                linewidth=HAIRLINE_WIDTH,
                linestyle=(0, (4, 3)),
                label=f"Negative clip of {NEGATIVE_CLIP:g}",
            ),
        ],
        loc="outside upper left",
        ncols=3,
        frameon=False,
        fontsize=9,
        labelcolor=colours["ink"],
    )
    fig.savefig(path, dpi=200, facecolor=colours["surface"])


if __name__ == "__main__":
    results = measure(image_path=Path(sys.argv[1]))
    for theme, colours in THEMES.items():
        plot_kinds(
            results=results,
            colours=colours,
            path=OUTPUT_DIR / f"hole_kinds_{theme}.png",
        )
        plot_values(
            results=results,
            colours=colours,
            path=OUTPUT_DIR / f"hole_values_{theme}.png",
        )
