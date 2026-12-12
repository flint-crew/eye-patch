# Negative holes in the flood fill

`--convolve-first-fill-holes-negative-clip` leaves the significantly negative
pixels of a hole out of the clean mask ({ref}`fill-holes-negative-clip`). This
page describes where the holes come from, how the negative pixels are picked
out, and what a clip leaves unfilled.

## Where the holes come from

The flood floor of a scale is the pixels of the filtered image that are above
the flood clip. An island of emission in it is rarely solid. Wherever the
filtered image dips below the floor inside the island, the floor has a hole. The
holes are filled before the flood fill, so that an island covers everything it
encloses.

There are two kinds of hole:

- Dips in faint emission, which the `open` filter deepens ({doc}`flood_bias`).
  They are many and small, and the sky in them is not negative. They should be
  filled.
- Negative bowls, around bright sources and artefacts. They are few and large,
  and the clean should not reach into them.

At a scale of `8` in one EMU image of the Galactic plane the floor had 3,269
holes, with a median size of 19 pixels. Only 40 of them held a significantly
negative pixel, but those pixels were a fifth of all the pixels in holes.

<!-- The figures are made with docs/scripts/hole_pixels_figure.py -->

```{figure} _static/hole_kinds_light.png
:alt: Three panels. The smoothed image has a large negative bowl with a bright source inside it, in a field of emission. The flood floor covers most of the panel, with the bowl and several smaller patches missing from it as holes. In the last panel most of the bowl is marked as left unfilled, and its rim and the smaller holes are marked as filled.
:figclass: only-light
:width: 100%

A negative bowl in that image, at a scale of `8`. Each panel is 22.5 arcminutes
across. The bowl of the smoothed image (left) is a hole of the flood floor
(middle), beside several smaller holes. With a negative clip of `3` (right) most
of the bowl is left unfilled, while its rim and the smaller holes are filled.
```

```{figure} _static/hole_kinds_dark.png
:alt: Three panels. The smoothed image has a large negative bowl with a bright source inside it, in a field of emission. The flood floor covers most of the panel, with the bowl and several smaller patches missing from it as holes. In the last panel most of the bowl is marked as left unfilled, and its rim and the smaller holes are marked as filled.
:figclass: only-dark
:width: 100%

A negative bowl in that image, at a scale of `8`. Each panel is 22.5 arcminutes
across. The bowl of the smoothed image (left) is a hole of the flood floor
(middle), beside several smaller holes. With a negative clip of `3` (right) most
of the bowl is left unfilled, while its rim and the smaller holes are filled.
```

## Picking out the negative pixels

The filtered image can not say which pixels are negative, as the `open` filter
has lowered all of them. They are judged on the image smoothed to the scale
without the `open` filter, whose noise is centred on zero:

1. Find the holes, which are the pixels that filling adds to the flood floor.
2. Smooth the image with the Gaussian of the scale. At a scale of `0` the image
   is used as it is.
3. Measure the noise of the smoothed image outside the flood floor, which leaves
   out the emission. It is the median absolute deviation, as a standard
   deviation. Blanked pixels are left out.
4. Leave unfilled every pixel of a hole that is below minus the clip times that
   noise. Every other pixel of a hole is filled.

The choice is made pixel by pixel, and not hole by hole. The deep part of a bowl
is left unfilled, and its shallow rim is filled. A bright source inside a bowl
is part of the floor and not of the hole, so the clip does not touch it.

Only holes are judged. Negative sky that the floor does not enclose is outside
the mask already.

```{figure} _static/hole_values_light.png
:alt: The distribution of the pixels of the holes, by their value in the smoothed image in units of its noise. Most are in a peak just above zero, within the distribution of the sky outside the floor, which is centred on zero and has little beyond three times the noise either side. A long tail reaches down to twelve times the noise below zero. The fifth of the hole pixels below minus three is marked as left unfilled, and the rest as filled.
:figclass: only-light
:width: 100%

The pixels of the holes of the same image at a scale of `8`, by their value in
the smoothed image. Most are within the noise of the sky outside the floor
(line), and are filled. The tail to the left is the negative bowls, which a clip
of `3` leaves unfilled. Each curve is scaled to its peak.
```

```{figure} _static/hole_values_dark.png
:alt: The distribution of the pixels of the holes, by their value in the smoothed image in units of its noise. Most are in a peak just above zero, within the distribution of the sky outside the floor, which is centred on zero and has little beyond three times the noise either side. A long tail reaches down to twelve times the noise below zero. The fifth of the hole pixels below minus three is marked as left unfilled, and the rest as filled.
:figclass: only-dark
:width: 100%

The pixels of the holes of the same image at a scale of `8`, by their value in
the smoothed image. Most are within the noise of the sky outside the floor
(line), and are filled. The tail to the left is the negative bowls, which a clip
of `3` leaves unfilled. Each curve is scaled to its peak.
```

## Choosing a clip

A clip of `3` is a reasonable start, as noise rarely reaches it. The table gives
the share of the hole pixels that a clip leaves unfilled in the same image. It
falls slowly as the clip rises, as the bowls are deep.

| Scale | Clip of `2` | `3` | `4` | `5` |
| ----- | ----------- | --- | --- | --- |
| `8`   | 26%         | 20% | 15% | 11% |
| `16`  | 44%         | 35% | 28% | 22% |
| `32`  | 29%         | 25% | 22% | 20% |
| `64`  | 28%         | 25% | 22% | 20% |

With a clip of `3` the masks of this image are 1% to 3% smaller at scales of `8`
to `64`, and unchanged at a scale of `0` and at scales of `92` and above. The
masks of a second image, which has no bowls, change by 11 pixels in all.

A clip of `0` leaves unfilled every hole pixel that is below zero, which is
close to half of them at a scale of `8`. The clip can not be negative.

## Limits

- One noise is measured for the whole image at each scale. Where the noise
  varies across an image, as after a primary beam correction, the clip is too
  low in the noisy parts and too high in the quiet parts.
- The noise is measured outside the flood floor, so it changes with the floor.
  With `--convolve-first-flood-bias-factor`, the mask of a lower floor does not
  always contain the mask of a higher one.
