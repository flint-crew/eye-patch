# The bias of the `open` filter

The `open` filter pushes the noise of an image below zero. We call the size of
that push the bias, and `--convolve-first-flood-bias-factor` uses it to lower
the flood floor ({ref}`flood-bias-factor`). This page explains where the bias
comes from, how it is measured, and how the floor is set from it.

## The noise moves below zero

The `open` filter slides a box, as wide as the scale, over the image. It first
takes the lowest value in each box, and then the highest of those lows. Emission
that is wider than the box survives this. Noise does not: a box of noise nearly
always holds a negative pixel, so the noise comes out below zero everywhere. A
bigger box finds a deeper negative, which is why the noise sits lower at larger
scales. The smoothing that follows does not move it back.

<!-- The figures are made with docs/scripts/open_filter_bias_figure.py -->

```{figure} _static/open_filter_bias_light.png
:alt: Four rows of distributions of pixel values, at scales of 8, 32, 128 and 512. In every row the image that is only smoothed is centred on zero. The image that is open filtered first is centred below zero, at 0.7 times the noise of the image below it at a scale of 8, 1.6 at 32, 2.2 at 128 and 2.9 at 512.
:figclass: only-light
:width: 100%

The pixel values of an EMU image of the Galactic plane at four scales. With
smoothing alone, the noise stays centred on zero. With the `open` filter first,
it is centred below zero, and lower still at larger scales. Each curve is scaled
to its peak, and each image is divided by the sum of its smoothing kernel so
that the scales share an axis.
```

```{figure} _static/open_filter_bias_dark.png
:alt: Four rows of distributions of pixel values, at scales of 8, 32, 128 and 512. In every row the image that is only smoothed is centred on zero. The image that is open filtered first is centred below zero, at 0.7 times the noise of the image below it at a scale of 8, 1.6 at 32, 2.2 at 128 and 2.9 at 512.
:figclass: only-dark
:width: 100%

The pixel values of an EMU image of the Galactic plane at four scales. With
smoothing alone, the noise stays centred on zero. With the `open` filter first,
it is centred below zero, and lower still at larger scales. Each curve is scaled
to its peak, and each image is divided by the sum of its smoothing kernel so
that the scales share an axis.
```

Simulated noise does the same thing, so this comes from the filter and not from
the sky.

## Measuring the bias

The bias is the value that the noise is centred on. We cannot just take the
median of the filtered image, because emission would pull it up. Instead, the
noise is picked out in two steps:

1. Keep only the pixels at or below zero. Emission is mostly above zero, so
   these are mostly noise.
2. Leave out the pixels below twice the centre. The median of what is left is
   the centre.

An example helps. Say the noise is centred on −1. Step 1 keeps everything up to
zero, which is 1 above the centre. The noise has now lost its top but not its
bottom, so its median is too low (by 13% at a scale of `8` in the image above).
Step 2 leaves out everything below −2, which is 1 below the centre. The noise is
now cut evenly on both sides, and its median is the centre.

<!-- The figure is made with docs/scripts/bias_measure_figure.py -->

```{figure} _static/bias_measure_light.png
:alt: Two rows, each a bell-shaped peak of pixel values that is centred below zero. In the first row the pixels above zero are left out, and the median of the pixels kept is below the centre of the peak. In the second row the pixels below twice the centre are left out as well, so the pixels kept reach equally far either side of the centre, and their median is on the centre.
:figclass: only-light
:width: 100%

A sketch of the two steps, not real data. After step 1 (top) the noise is cut on
one side only, and the median of what is left is below the centre. After step 2
(bottom) it is cut evenly on both sides, and the median is on the centre.
```

```{figure} _static/bias_measure_dark.png
:alt: Two rows, each a bell-shaped peak of pixel values that is centred below zero. In the first row the pixels above zero are left out, and the median of the pixels kept is below the centre of the peak. In the second row the pixels below twice the centre are left out as well, so the pixels kept reach equally far either side of the centre, and their median is on the centre.
:figclass: only-dark
:width: 100%

A sketch of the two steps, not real data. After step 1 (top) the noise is cut on
one side only, and the median of what is left is below the centre. After step 2
(bottom) it is cut evenly on both sides, and the median is on the centre.
```

There is a catch: step 2 needs the centre, which is the very thing being
measured. So the centre is found by trial and error. A guess is made, step 2 is
done with it, and the median is taken. If the median is above the guess, the
guess is raised. If not, it is lowered. This repeats until the two agree.

Blanked pixels are left out. A large image is measured from about two million of
its pixels, taken on a regular grid. If no bias is found, the floor is left
alone and a warning is logged.

## Setting the floor

With the option, the flood floor at a scale above `0` is:

{math}`\mathrm{Floor} = \mathrm{FloodClip} \times \mathrm{MAC} + (1 - \mathrm{Factor}) \times \mathrm{Bias}`

The first term is the floor without the option. The bias is negative, so the
second term lowers the floor. A factor of `1` changes nothing, and smaller
factors lower the floor further.

With a flood clip of `0`, the factor is simply where the floor sits between the
centre of the noise and zero. A factor of `0.75` puts it three quarters of the
way up from the centre, and a factor of `1` puts it at zero.

```{figure} _static/flood_floor_levels_light.png
:alt: Two rows, for scales of 8 and 64, of the distribution of the filtered pixel values, with the flood floors of factors 1, 0.75 and 0.5 drawn over it. At a scale of 8 all three floors are within the bulk of the noise. At a scale of 64 they are further from its centre, and the floors at 1 and 0.75 are clear of it.
:figclass: only-light
:width: 100%

The floors of three factors, drawn over the filtered pixel values of the same
image with a flood clip of `0`. At a scale of `8` every floor is inside the
noise. At `64` the noise sits lower, so the same factors leave the floor further
above it.
```

```{figure} _static/flood_floor_levels_dark.png
:alt: Two rows, for scales of 8 and 64, of the distribution of the filtered pixel values, with the flood floors of factors 1, 0.75 and 0.5 drawn over it. At a scale of 8 all three floors are within the bulk of the noise. At a scale of 64 they are further from its centre, and the floors at 1 and 0.75 are clear of it.
:figclass: only-dark
:width: 100%

The floors of three factors, drawn over the filtered pixel values of the same
image with a flood clip of `0`. At a scale of `8` every floor is inside the
noise. At `64` the noise sits lower, so the same factors leave the floor further
above it.
```

So one factor is not equally strict at every scale. At larger scales the noise
sits further below zero but is no wider, so the floor ends up further above it.
The table shows this for the same image. The centre and the width of the noise
(its standard deviation) are in units of the noise of the image. The last three
columns give how many widths the floor is above the centre.

| Scale | Centre | Width | Factor `1` | Factor `0.75` | Factor `0.5` |
| ----- | ------ | ----- | ---------- | ------------- | ------------ |
| `8`   | −0.72  | 0.59  | 1.2        | 0.9           | 0.6          |
| `16`  | −1.19  | 0.56  | 2.1        | 1.6           | 1.1          |
| `32`  | −1.60  | 0.56  | 2.9        | 2.1           | 1.4          |
| `64`  | −1.93  | 0.54  | 3.5        | 2.7           | 1.8          |
| `128` | −2.23  | 0.54  | 4.2        | 3.1           | 2.1          |
| `256` | −2.54  | 0.53  | 4.8        | 3.6           | 2.4          |
| `512` | −2.94  | 0.65  | 4.5        | 3.4           | 2.3          |

This is why the smallest scale above `0` grows the most, and lets in the most
noise. Keep in mind that the table is for one image. In a second image the same
factors were stricter: a factor of `1` put the floor 1.8 widths above the centre
at a scale of `8`, and 6.0 at `64`.

With a low flood clip the second term is the larger of the two, and the floor is
close to one flat level per scale that is set by the noise. In the image above
at a scale of `8`, with a flood clip of `0.025` and a factor of `0.75`, the
first term is typically 0.06 times the noise of the image and the second is
−0.18. The minimum absolute clip still lifts the floor beside deep negatives,
and it alone sets the seeds.

## The edge of the image and blanked pixels

The smoothing treats blanked pixels, and everything beyond the edge of the
image, as zero. This pulls the noise next to them up towards zero, so lowering
the floor by the full amount there would be too much. Near an edge or a blanked
region the floor is instead lowered by less, in proportion to how much of the
smoothing kernel lies on real sky. On a blanked pixel it is not lowered at all.

Without this, the noise along the edge of an image would sit above the lowered
floor, and everything inside that ring would be filled as a hole.

## Limits

- At scales of `16` and above, nearly all of the sky that is added is already in
  the mask of a smaller scale ({ref}`flood-bias-factor`). New sky comes almost
  only from the smallest scale, which is also the one that lets in the most
  noise.
- There is one bias per scale for the whole image. If the noise varies across
  the image, as it does after a primary beam correction, the floor is too low in
  the quiet parts and the masks can spread over them. In a simulated image with
  four times more noise at the edge than in the middle, a factor of `0.5` masked
  most of the quiet middle at scales of `16` and `32`. With even noise, or with
  a factor of `0.75`, less than a tenth of it was masked.
- Faint emission over much of an image pulls the measured bias towards zero,
  most of all at the smallest scales. The floor is then lowered by less than the
  factor asks for.
- Wide, shallow negative bowls do the opposite, and the floor is lowered by
  more.
