"""Make the figures in docs/flood_bias.md. The first shows the noise of an image
moving below zero as it is open filtered and convolved to larger scales. The second
shows where ``convolve_first_flood_bias_factor`` puts the flood floor against that
noise. They are made from an image that is not part of the repository: the round 2
image of beam 23 of SB70271, an EMU field in the Galactic plane. From the root of
the repository run:

    uv run --with matplotlib python docs/scripts/open_filter_bias_figure.py <image.fits>

which writes a light and a dark version of each figure to docs/_static, one for each
of the furo themes, and logs the numbers of the table in docs/flood_bias.md.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
from astropy.io import fits
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from eye_patch.convolve import (
    _median_absolute_deviation_std,
    _open_filter_bias,
    _scale_kernel,
    convolve_image_by_scale,
)
from eye_patch.logging import logger

OUTPUT_DIR = Path(__file__).parent.parent / "_static"

# Surfaces of the furo themes, as in adaptive_mac_figure.py
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#0b0b0b",
        "secondary": "#52514e",
        "axis": "#c3c2b7",
        "filtered": "#2a78d6",
    },
    "dark": {
        "surface": "#131416",
        "ink": "#f0efec",
        "secondary": "#c3c2b7",
        "axis": "#383835",
        "filtered": "#3987e5",
    },
}

# The scales of the table, and those drawn in each of the figures
SCALES = (8, 16, 32, 64, 128, 256, 512)
SHIFT_SCALES = (8, 32, 128, 512)
FLOOR_SCALES = (8, 64)
FACTORS = (1.0, 0.75, 0.5)
# Pixel values are counted in bins of 0.05 times the noise of the image
BIN_EDGES = np.linspace(-6.0, 6.0, 241)
BIN_CENTRES = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])

# Line widths in points, which are about 2 and 1 screen pixels at the docs width
LINE_WIDTH = 1.44
HAIRLINE_WIDTH = 0.72


class ScaleDistribution(NamedTuple):
    """The pixel values of an image taken to a scale, in units of the noise of the
    image. The counts are scaled to their peak."""

    bias: float
    """Centre of the noise of the filtered image, as the masking measures it"""
    scatter: float
    """Standard deviation of that noise, from the values below its centre"""
    filtered: np.ndarray
    """Counts of the open filtered and convolved image"""
    smoothed: np.ndarray | None
    """Counts of the image convolved without the open filter"""


def _counts(values: np.ndarray) -> np.ndarray:
    counts = np.histogram(values, bins=BIN_EDGES)[0].astype(np.float64)
    return counts / counts.max()


def measure(image_path: Path) -> dict[int, ScaleDistribution]:
    """The distribution of the pixels at each of the scales. Every convolved image
    is divided by the sum of its kernel, which puts the scales in the same units."""
    image = np.squeeze(fits.getdata(image_path)).astype(np.float32)
    image = np.where(np.isfinite(image), image, 0.0).astype(np.float32)
    valid = image != 0
    noise = _median_absolute_deviation_std(values=image[valid])

    distributions = {}
    for scale in SCALES:
        unit = noise * float(_scale_kernel(scale=scale, dtype=np.float64).sum())
        filtered = convolve_image_by_scale(image_data=image, scale=scale)
        bias = _open_filter_bias(base_image=image, convolved_image=filtered) / unit
        values = filtered[valid] / unit
        below = values[values <= bias]
        scatter = 1.4826 * float(np.median(np.abs(below - bias)))
        distributions[scale] = ScaleDistribution(
            bias=bias,
            scatter=scatter,
            filtered=_counts(values),
            smoothed=_counts(
                convolve_image_by_scale(
                    image_data=image, scale=scale, open_filter=False
                )[valid]
                / unit
            )
            if scale in SHIFT_SCALES
            else None,
        )
    return distributions


def _minus(text: str) -> str:
    return text.replace("-", "\N{MINUS SIGN}")


def _style(ax, colours: dict[str, str]) -> None:
    """A row of a figure has a baseline, and no axis for its counts"""
    ax.set_facecolor(colours["surface"])
    ax.set_yticks([])
    ax.tick_params(colors=colours["secondary"], labelsize=9, length=0)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(colours["axis"])
    ax.spines["bottom"].set_linewidth(HAIRLINE_WIDTH)


def plot_shift(
    distributions: dict[int, ScaleDistribution], colours: dict[str, str], path: Path
) -> None:
    """Plot the pixel values at each scale, with and without the open filter"""
    fig = Figure(figsize=(7.5, 4.4), facecolor=colours["surface"], layout="constrained")
    axes = fig.subplots(len(SHIFT_SCALES), 1, sharex=True)
    for ax, scale in zip(axes, SHIFT_SCALES, strict=True):
        distribution = distributions[scale]
        _style(ax=ax, colours=colours)
        ax.axvline(0.0, color=colours["axis"], linewidth=HAIRLINE_WIDTH, zorder=0)
        ax.fill_between(
            BIN_CENTRES, distribution.filtered, color=colours["filtered"], linewidth=0
        )
        ax.plot(
            BIN_CENTRES,
            distribution.smoothed,
            color=colours["secondary"],
            linewidth=LINE_WIDTH,
        )
        ax.plot(
            [distribution.bias] * 2,
            [0.0, 1.0],
            color=colours["ink"],
            linewidth=HAIRLINE_WIDTH,
        )
        ax.text(
            1.0,
            0.95,
            f"Scale {scale}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            color=colours["ink"],
        )
        ax.text(
            1.0,
            0.6,
            _minus(f"Noise centred on {distribution.bias:.1f}"),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color=colours["secondary"],
        )
        ax.set_ylim(0.0, 1.08)

    axes[-1].set_xlim(-4.5, 4.0)
    axes[-1].set_xlabel(
        "Pixel value, in units of the noise of the image",
        fontsize=9,
        color=colours["secondary"],
    )
    fig.legend(
        handles=[
            Patch(facecolor=colours["filtered"], label="Open filter, then smoothed"),
            Line2D(
                [],
                [],
                color=colours["secondary"],
                linewidth=LINE_WIDTH,
                label="Smoothed only",
            ),
            Line2D(
                [],
                [],
                color=colours["ink"],
                linewidth=HAIRLINE_WIDTH,
                label="Centre of the noise",
            ),
        ],
        loc="outside upper left",
        ncols=3,
        frameon=False,
        fontsize=9,
        labelcolor=colours["ink"],
    )
    fig.savefig(path, dpi=200, facecolor=colours["surface"])


def plot_floors(
    distributions: dict[int, ScaleDistribution], colours: dict[str, str], path: Path
) -> None:
    """Plot the filtered pixel values of two scales, with the flood floor of each
    factor drawn over them. The floors are those of a flood clip of 0."""
    fig = Figure(figsize=(7.5, 3.6), facecolor=colours["surface"], layout="constrained")
    axes = fig.subplots(len(FLOOR_SCALES), 1, sharex=True)
    for ax, scale in zip(axes, FLOOR_SCALES, strict=True):
        distribution = distributions[scale]
        _style(ax=ax, colours=colours)
        ax.fill_between(
            BIN_CENTRES, distribution.filtered, color=colours["filtered"], linewidth=0
        )
        ax.plot(
            [distribution.bias] * 2,
            [0.0, 1.0],
            color=colours["ink"],
            linewidth=HAIRLINE_WIDTH,
            linestyle=(0, (4, 3)),
        )
        for factor in FACTORS:
            level = (1.0 - factor) * distribution.bias
            ax.plot([level] * 2, [0.0, 1.0], color=colours["ink"], linewidth=LINE_WIDTH)
            ax.text(
                level,
                1.05,
                f"{factor:g}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=colours["ink"],
            )
        ax.text(
            0.0,
            0.95,
            f"Scale {scale}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            color=colours["ink"],
        )
        ax.set_ylim(0.0, 1.3)

    axes[-1].set_xlim(-3.6, 0.9)
    axes[-1].set_xlabel(
        "Pixel value, in units of the noise of the image",
        fontsize=9,
        color=colours["secondary"],
    )
    fig.legend(
        handles=[
            Patch(facecolor=colours["filtered"], label="Open filter, then smoothed"),
            Line2D(
                [],
                [],
                color=colours["ink"],
                linewidth=HAIRLINE_WIDTH,
                linestyle=(0, (4, 3)),
                label="Centre of the noise",
            ),
            Line2D(
                [],
                [],
                color=colours["ink"],
                linewidth=LINE_WIDTH,
                label="Flood floor, at the factor above it",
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
    distributions = measure(image_path=Path(sys.argv[1]))
    # The rows of the table: the centre and the scatter of the noise, then how many
    # times the scatter the floor of each factor is above the centre
    for scale, distribution in distributions.items():
        heights = ", ".join(
            f"{factor:g}: {factor * abs(distribution.bias) / distribution.scatter:.1f}"
            for factor in FACTORS
        )
        logger.info(
            f"{scale=}: centre {distribution.bias:.2f}, scatter {distribution.scatter:.2f}, floor above the centre at a factor of {heights}"
        )
    for theme, colours in THEMES.items():
        plot_shift(
            distributions=distributions,
            colours=colours,
            path=OUTPUT_DIR / f"open_filter_bias_{theme}.png",
        )
        plot_floors(
            distributions=distributions,
            colours=colours,
            path=OUTPUT_DIR / f"flood_floor_levels_{theme}.png",
        )
