"""Make the figure in docs/masking.md that shows a negative bowl left out of a clean
mask by ``convolve_first_fill_holes_negative_clip``. It is made from an image that is
not part of the repository: the round 2 image of beam 23 of SB70271, an EMU field in
the Galactic plane, masked with the settings of the round that followed. From the
root of the repository run:

    uv run --with matplotlib python docs/scripts/negative_holes_figure.py <image.fits>

which writes a light and a dark version of the figure to docs/_static, one for each
of the furo themes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, SymLogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from eye_patch.convolve import (
    _create_convolved_scale_mask,
    _median_absolute_deviation_std,
    convolve_image_by_scale,
)
from eye_patch.options import MaskingOptions

OUTPUT_DIR = Path(__file__).parent.parent / "_static"

# Surfaces of the furo themes, as in adaptive_mac_figure.py. The smoothed image is
# drawn from the negative colour, through the neutral one at zero, to the positive
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#0b0b0b",
        "secondary": "#52514e",
        "axis": "#c3c2b7",
        "mask": "#898781",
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
        "negative": "#3987e5",
        "neutral": "#383835",
        "positive": "#d95926",
    },
}

SCALE = 16
NEGATIVE_CLIP = 3.0
# The negative bowl, as (row, column), and half the width of the cutout around it.
# The pixels are 2.25 arcseconds, so the cutout is 15 arcminutes across
CENTRE = (3525, 2600)
HALF_WIDTH = 200
# The smoothed image is drawn out to this many times its noise: linearly within the
# negative clip either side of zero, and logarithmically beyond it
STRETCH = 100.0
MASKING = {
    "convolve_first": True,
    "seed_clip": 1.0125,
    "flood_clip": 0.025,
    "mac_box_size": 200,
    "mac_adaptive_max_depth": 2,
    "mac_adaptive_skew_delta": 0.2,
    "beam_shape_erode_minimum_response": 0.75,
}

# A line width in points, which is about 1 screen pixel at the docs width
HAIRLINE_WIDTH = 0.72


def make_panels(image_path: Path) -> dict[str, np.ndarray]:
    """The cutouts of the three panels: the image smoothed to the scale, in units of
    its noise, and the mask of the scale with and without the option"""
    header = fits.getheader(image_path)
    image = np.squeeze(fits.getdata(image_path)).astype(np.float32)
    masks = {
        name: _create_convolved_scale_mask(
            base_image=image,
            fits_header=header,
            scale=SCALE,
            masking_options=MaskingOptions(
                **MASKING, convolve_first_fill_holes_negative_clip=clip
            ),
        )
        for name, clip in (("filled", None), ("unfilled", NEGATIVE_CLIP))
    }
    smoothed = convolve_image_by_scale(image_data=image, scale=SCALE, open_filter=False)
    noise = _median_absolute_deviation_std(values=smoothed[~masks["filled"]])

    cutout = tuple(slice(centre - HALF_WIDTH, centre + HALF_WIDTH) for centre in CENTRE)
    return {
        "smoothed": smoothed[cutout] / noise,
        "filled": masks["filled"][cutout],
        "unfilled": masks["unfilled"][cutout],
    }


def plot(panels: dict[str, np.ndarray], colours: dict[str, str], path: Path) -> None:
    """Plot the smoothed image beside the mask of the scale with every hole filled,
    and the mask with the significantly negative hole pixels left unfilled"""
    fig = Figure(
        figsize=(7.5, 3.25), facecolor=colours["surface"], layout="constrained"
    )
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 0.045))
    axes = [fig.add_subplot(grid[0, column]) for column in range(3)]
    for ax, title in zip(
        axes,
        (
            f"Image smoothed to a scale of {SCALE}",
            "Mask with every hole filled",
            f"Mask with a negative clip of {NEGATIVE_CLIP:g}",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=10, color=colours["ink"])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(colours["axis"])
            spine.set_linewidth(HAIRLINE_WIDTH)

    brightness = axes[0].imshow(
        panels["smoothed"],
        origin="lower",
        cmap=LinearSegmentedColormap.from_list(
            "bowl", [colours["negative"], colours["neutral"], colours["positive"]]
        ),
        norm=SymLogNorm(linthresh=NEGATIVE_CLIP, vmin=-STRETCH, vmax=STRETCH),
        interpolation="nearest",
    )
    in_mask = ListedColormap([colours["surface"], colours["mask"]])
    for ax, name in zip(axes[1:], ("filled", "unfilled"), strict=True):
        ax.imshow(
            panels[name],
            origin="lower",
            cmap=in_mask,
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
    # The same line on each panel encloses the pixels that the option tests for
    for ax in axes:
        ax.contour(
            panels["smoothed"],
            levels=[-NEGATIVE_CLIP],
            colors=colours["ink"],
            linewidths=HAIRLINE_WIDTH,
            linestyles="solid",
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
            Patch(facecolor=colours["mask"], label="In the clean mask"),
            legend_ax.plot(
                [],
                [],
                color=colours["ink"],
                linewidth=HAIRLINE_WIDTH,
                label=rf"Smoothed image at $-{NEGATIVE_CLIP:g}\sigma$",
            )[0],
        ],
        loc="upper center",
        ncols=2,
        frameon=False,
        fontsize=9,
        labelcolor=colours["ink"],
    )

    fig.savefig(path, dpi=200, facecolor=colours["surface"])


if __name__ == "__main__":
    panels = make_panels(image_path=Path(sys.argv[1]))
    for theme, colours in THEMES.items():
        plot(
            panels=panels,
            colours=colours,
            path=OUTPUT_DIR / f"negative_holes_{theme}.png",
        )
