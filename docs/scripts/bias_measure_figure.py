"""Make the figure in docs/flood_bias.md that shows how the bias of the open filter
is measured. It is a sketch with an idealised peak for the noise, and reads no
image. From the root of the repository run:

    uv run --with matplotlib python docs/scripts/bias_measure_figure.py

which writes a light and a dark version of the figure to docs/_static, one for each
of the furo themes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

OUTPUT_DIR = Path(__file__).parent.parent / "_static"

# Surfaces of the furo themes, as in open_filter_bias_figure.py
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#0b0b0b",
        "secondary": "#52514e",
        "axis": "#c3c2b7",
        "left_out": "#e1e0d9",
        "kept": "#2a78d6",
    },
    "dark": {
        "surface": "#131416",
        "ink": "#f0efec",
        "secondary": "#c3c2b7",
        "axis": "#383835",
        "left_out": "#2c2c2a",
        "kept": "#3987e5",
    },
}

# The noise of the sketch is a normal peak, in arbitrary units. Its centre is close
# enough to zero that the cut at zero takes a clear share of it
CENTRE = -1.0
SPREAD = 1.0
VALUES = np.linspace(-4.3, 2.3, 1321)
PEAK = np.exp(-((VALUES - CENTRE) ** 2) / (2.0 * SPREAD**2))

# Line widths in points, which are about 2 and 1 screen pixels at the docs width
LINE_WIDTH = 1.44
HAIRLINE_WIDTH = 0.72


def _median(kept: np.ndarray) -> float:
    """The median of the pixels of the peak that are kept"""
    cumulative = np.cumsum(np.where(kept, PEAK, 0.0))
    return float(VALUES[np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def plot(colours: dict[str, str], path: Path) -> None:
    """Plot the pixels that each of the two steps keeps, and their median"""
    fig = Figure(figsize=(7.5, 3.9), facecolor=colours["surface"], layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    # The title of each step, the pixels that it keeps, the values that it cuts the
    # peak at, and where the median of its pixels is
    steps = (
        (
            "Step 1: keep the pixels at or below zero",
            VALUES <= 0.0,
            (0.0,),
            "below the centre",
        ),
        (
            "Step 2: leave out the pixels below twice the centre",
            (VALUES <= 0.0) & (VALUES >= 2.0 * CENTRE),
            (2.0 * CENTRE, 0.0),
            "on the centre",
        ),
    )
    for ax, (title, kept, cuts, where) in zip(axes, steps, strict=True):
        ax.set_facecolor(colours["surface"])
        ax.set_title(title, loc="left", fontsize=10, color=colours["ink"])
        ax.set_yticks([])
        ax.tick_params(colors=colours["secondary"], labelsize=9, length=0)
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(colours["axis"])
        ax.spines["bottom"].set_linewidth(HAIRLINE_WIDTH)

        ax.fill_between(VALUES, PEAK, color=colours["left_out"], linewidth=0)
        ax.fill_between(VALUES, PEAK, where=kept, color=colours["kept"], linewidth=0)
        # A gap in the colour of the surface parts the pixels kept from those left
        # out, and a thinner line marks the centre of the peak
        for cut in cuts:
            ax.plot(
                [cut] * 2, [0.0, 1.0], color=colours["surface"], linewidth=LINE_WIDTH
            )
        ax.plot(
            [CENTRE] * 2, [0.0, 1.0], color=colours["surface"], linewidth=HAIRLINE_WIDTH
        )

        median = _median(kept=kept)
        ax.plot(
            [median] * 2,
            [0.0, 1.18],
            color=colours["ink"],
            linewidth=LINE_WIDTH,
            linestyle=(0, (4, 3)),
        )
        ax.text(
            median - 0.12,
            1.12,
            f"Median of the pixels kept, {where}",
            ha="right",
            va="center",
            fontsize=9,
            color=colours["ink"],
        )
        ax.text(
            0.15,
            0.7,
            "Left out:\nmay hold emission",
            ha="left",
            va="center",
            fontsize=9,
            color=colours["secondary"],
        )
        ax.set_ylim(0.0, 1.25)

    axes[1].text(
        2.0 * CENTRE - 0.15,
        0.7,
        "Left out:\nas far below the centre\nas zero is above it",
        ha="right",
        va="center",
        fontsize=9,
        color=colours["secondary"],
    )
    axes[1].set_xlim(VALUES[0], VALUES[-1])
    axes[1].set_xticks(
        [2.0 * CENTRE, CENTRE, 0.0], ["2 \N{MULTIPLICATION SIGN} centre", "centre", "0"]
    )
    axes[1].set_xlabel(
        "Pixel value of the filtered image (a sketch, not data)",
        fontsize=9,
        color=colours["secondary"],
    )
    fig.savefig(path, dpi=200, facecolor=colours["surface"])


if __name__ == "__main__":
    for theme, colours in THEMES.items():
        plot(colours=colours, path=OUTPUT_DIR / f"bias_measure_{theme}.png")
