# The bias of the `open` filter

`--convolve-first-flood-bias-factor` lowers the flood floor by a share of the
bias that the `open` filter puts on the noise ({ref}`flood-bias-factor`). This
page describes where that bias comes from, how it is measured, and how the floor
is set from it.

## The noise moves below zero

The `open` filter is a minimum filter followed by a maximum filter, each over a
box as wide as the scale. A pixel ends with the highest of the minimums of the
boxes that cover it. In noise every box holds a deep negative, so every minimum
is below zero, and so is the highest of them. A larger box holds a deeper
minimum, so the noise moves further below zero as the scale grows. The smoothing
that follows does not move it back.

<!-- The figures are made with docs/scripts/open_filter_bias_figure.py -->

```{figure} _static/open_filter_bias_light.png
:alt: Four rows of distributions of pixel values, at scales of 8, 32, 128 and 512. In every row the image that is only smoothed is centred on zero. The image that is open filtered first is centred below zero, at 0.7 times the noise of the image below it at a scale of 8, 1.6 at 32, 2.2 at 128 and 2.9 at 512.
:figclass: only-light
:width: 100%

The pixel values of an EMU image of the Galactic plane at four scales. Smoothed
alone, the noise stays centred on zero. With the `open` filter first it is
centred below zero, and further below at larger scales. Each image is divided by
the sum of its smoothing kernel, so that the scales share an axis, and each
curve is scaled to its peak.
```

```{figure} _static/open_filter_bias_dark.png
:alt: Four rows of distributions of pixel values, at scales of 8, 32, 128 and 512. In every row the image that is only smoothed is centred on zero. The image that is open filtered first is centred below zero, at 0.7 times the noise of the image below it at a scale of 8, 1.6 at 32, 2.2 at 128 and 2.9 at 512.
:figclass: only-dark
:width: 100%

The pixel values of an EMU image of the Galactic plane at four scales. Smoothed
alone, the noise stays centred on zero. With the `open` filter first it is
centred below zero, and further below at larger scales. Each image is divided by
the sum of its smoothing kernel, so that the scales share an axis, and each
curve is scaled to its peak.
```

Simulated noise moves in the same way, so this is the filter and not the sky.

## Measuring the bias

The bias is the centre of that noise. It is measured from the filtered image, at
each scale above `0`, in two steps:

1. Keep the pixels at or below zero. Most emission is above zero, so these are
   mostly noise. Blanked pixels are left out.
2. Leave out the pixels below twice the centre, which are as far below the
   centre as zero is above it. The median of the pixels that are kept is the
   centre.

The first step cuts the noise on one side only, so the median of its pixels is
too low, by 13% at a scale of `8` in the image above. The second step cuts it by
as much on the other side, which leaves as many pixels below the centre as above
it.

<!-- The figure is made with docs/scripts/bias_measure_figure.py -->

```{figure} _static/bias_measure_light.png
:alt: Two rows, each a bell-shaped peak of pixel values that is centred below zero. In the first row the pixels above zero are left out, and the median of the pixels kept is below the centre of the peak. In the second row the pixels below twice the centre are left out as well, so the pixels kept reach equally far either side of the centre, and their median is on the centre.
:figclass: only-light
:width: 100%

A sketch of the two steps, with an idealised peak for the noise. The pixels at
or below zero (top) are cut on one side of the peak, and their median is below
its centre. Without the pixels below twice the centre (bottom) the peak is cut
by as much on both sides, and the median is on the centre.
```

```{figure} _static/bias_measure_dark.png
:alt: Two rows, each a bell-shaped peak of pixel values that is centred below zero. In the first row the pixels above zero are left out, and the median of the pixels kept is below the centre of the peak. In the second row the pixels below twice the centre are left out as well, so the pixels kept reach equally far either side of the centre, and their median is on the centre.
:figclass: only-dark
:width: 100%

A sketch of the two steps, with an idealised peak for the noise. The pixels at
or below zero (top) are cut on one side of the peak, and their median is below
its centre. Without the pixels below twice the centre (bottom) the peak is cut
by as much on both sides, and the median is on the centre.
```

The second step needs the centre before it can leave anything out, so the centre
is found by trial. A level is tried in its place. It is raised if the median of
the pixels kept is above it, and lowered if not, until the two agree.

The median of the whole image is not used, as emission pulls it up. A large
image is measured from about two million of its pixels, taken on a regular grid.
Should no bias be found, the floor is left where it is and a warning is logged.

## Setting the floor

With the option, the flood floor of a scale above `0` is:

{math}`\mathrm{Floor} = \mathrm{FloodClip} \times \mathrm{MAC} + (1 - \mathrm{Factor}) \times \mathrm{Bias}`

The first term is the floor without the option. The bias is negative, so a
factor below `1` lowers the floor, and a factor of `1` changes nothing. With a
flood clip of `0`, the factor is how far the floor is from the centre of the
noise towards zero: `0.75` is three quarters of the way, and `1` is zero itself.

```{figure} _static/flood_floor_levels_light.png
:alt: Two rows, for scales of 8 and 64, of the distribution of the filtered pixel values, with the flood floors of factors 1, 0.75 and 0.5 drawn over it. At a scale of 8 all three floors are within the bulk of the noise. At a scale of 64 they are further from its centre, and the floors at 1 and 0.75 are clear of it.
:figclass: only-light
:width: 100%

The flood floor of three factors over the filtered pixel values of the same
image, with a flood clip of `0`. At a scale of `8` every floor is within the
noise. At `64` the noise is centred further from zero, and the same factors are
stricter.
```

```{figure} _static/flood_floor_levels_dark.png
:alt: Two rows, for scales of 8 and 64, of the distribution of the filtered pixel values, with the flood floors of factors 1, 0.75 and 0.5 drawn over it. At a scale of 8 all three floors are within the bulk of the noise. At a scale of 64 they are further from its centre, and the floors at 1 and 0.75 are clear of it.
:figclass: only-dark
:width: 100%

The flood floor of three factors over the filtered pixel values of the same
image, with a flood clip of `0`. At a scale of `8` every floor is within the
noise. At `64` the noise is centred further from zero, and the same factors are
stricter.
```

One factor is not equally strict at every scale, as the noise is centred further
from zero at larger scales while its scatter changes little. The table gives the
centre and the scatter of the noise of the same image, in units of the noise of
the image, and how many times that scatter the floor is above the centre.

| Scale | Centre | Scatter | Factor `1` | Factor `0.75` | Factor `0.5` |
| ----- | ------ | ------- | ---------- | ------------- | ------------ |
| `8`   | −0.72  | 0.59    | 1.2        | 0.9           | 0.6          |
| `16`  | −1.19  | 0.56    | 2.1        | 1.6           | 1.1          |
| `32`  | −1.60  | 0.56    | 2.9        | 2.1           | 1.4          |
| `64`  | −1.93  | 0.54    | 3.5        | 2.7           | 1.8          |
| `128` | −2.23  | 0.54    | 4.2        | 3.1           | 2.1          |
| `256` | −2.54  | 0.53    | 4.8        | 3.6           | 2.4          |
| `512` | −2.94  | 0.65    | 4.5        | 3.4           | 2.3          |

This is why the smallest scale above `0` grows the most, and takes in the most
noise. The table describes one image, and the factor is not a signal-to-noise
cut. The minimum absolute clip still sets the first term, which raises the floor
beside deep negatives, and the seeds are unchanged.

## The edge of the image and blanked pixels

The smoothing reads everything beyond the edge of the image, and every blanked
pixel, as zero. That pulls the noise beside them towards zero, so there the last
term is multiplied by the share of the smoothing kernel that lies on valid sky.
On a blanked pixel the floor is not lowered at all.

Without this the noise along the edge would sit above a lowered floor, and
everything it encloses would be filled as a hole.

## Limits

- One bias is measured for the whole image at each scale. Where the noise varies
  across an image, as after a primary beam correction, the floor is too low in
  the quiet parts.
- Faint emission over much of an image pulls the measured bias towards zero,
  most of all at the smallest scales. The floor is then lowered by less than the
  factor asks for.
- Wide and shallow negative bowls do the opposite, and the floor is lowered by
  more.
