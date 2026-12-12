# Negative holes in the flood fill

`--convolve-first-fill-holes-negative-clip` keeps negative bowls out of the
clean mask ({ref}`fill-holes-negative-clip`). This page explains where the holes
come from, how the negative pixels are picked out, and how to choose a clip.

## Where the holes come from

The flood floor of a scale is every pixel of the filtered image that passes the
flood clip. An island of emission in it is rarely solid. Wherever the filtered
image dips below the floor inside an island, there is a hole. These holes are
filled before the flood fill, so that an island covers everything inside it.

Holes come in two kinds:

- Dips in faint emission, which the `open` filter makes deeper
  ({doc}`flood_bias`). There are many of them and they are small. The sky in
  them is not negative, so they should be filled.
- Negative bowls around bright sources and artefacts. There are few of them and
  they are large. The clean should stay out of them.

To give a sense of the numbers, the floor of one EMU image of the Galactic plane
had 3,269 holes at a scale of `8`, with a median size of 19 pixels. Only 40 of
them held a clearly negative pixel, but those pixels made up a fifth of all the
pixels in holes.

<!-- The figures are made with docs/scripts/hole_pixels_figure.py -->

```{figure} _static/hole_kinds_light.png
:alt: Three panels. The smoothed image has a large negative bowl with a bright source inside it, in a field of emission. The flood floor covers most of the panel, with the bowl and several smaller patches missing from it as holes. In the last panel most of the bowl is marked as left unfilled, and its rim and the smaller holes are marked as filled.
:figclass: only-light
:width: 100%

A negative bowl in that image, at a scale of `8`. Each panel is 22.5 arcminutes
across. The bowl in the smoothed image (left) is a hole in the flood floor
(middle), next to several smaller holes. With a negative clip of `3` (right)
most of the bowl is left unfilled, while its rim and the smaller holes are
filled.
```

```{figure} _static/hole_kinds_dark.png
:alt: Three panels. The smoothed image has a large negative bowl with a bright source inside it, in a field of emission. The flood floor covers most of the panel, with the bowl and several smaller patches missing from it as holes. In the last panel most of the bowl is marked as left unfilled, and its rim and the smaller holes are marked as filled.
:figclass: only-dark
:width: 100%

A negative bowl in that image, at a scale of `8`. Each panel is 22.5 arcminutes
across. The bowl in the smoothed image (left) is a hole in the flood floor
(middle), next to several smaller holes. With a negative clip of `3` (right)
most of the bowl is left unfilled, while its rim and the smaller holes are
filled.
```

## Picking out the negative pixels

The filtered image cannot tell us which pixels are negative, because the `open`
filter has lowered all of them. So the holes are checked against the image
smoothed to the scale without the `open` filter, where the noise is centred on
zero:

1. Find the holes. These are the pixels that filling adds to the flood floor.
2. Smooth the image with the Gaussian of the scale. At a scale of `0` the image
   is used as it is.
3. Measure the noise of the smoothed image outside the flood floor, which keeps
   the emission out of it. The noise is the median absolute deviation, scaled to
   a standard deviation, and blanked pixels are left out.
4. Leave unfilled every hole pixel that is below minus the clip times the noise.
   With a clip of `3`, that is every hole pixel more than three times the noise
   below zero. Fill the rest.

The choice is made pixel by pixel, not hole by hole. The deep part of a bowl is
left unfilled while its shallow rim is filled. A bright source inside a bowl is
part of the floor and not of the hole, so it stays in the mask.

Only holes are checked. Negative sky that no island encloses is outside the mask
already.

```{figure} _static/hole_values_light.png
:alt: The distribution of the pixels of the holes, by their value in the smoothed image in units of its noise. Most are in a peak just above zero, within the distribution of the sky outside the floor, which is centred on zero and has little beyond three times the noise either side. A long tail reaches down to twelve times the noise below zero. The fifth of the hole pixels below minus three is marked as left unfilled, and the rest as filled.
:figclass: only-light
:width: 100%

The hole pixels of the same image at a scale of `8`, by their value in the
smoothed image. Most sit within the noise of the sky outside the floor (line),
and are filled. The tail to the left is the negative bowls, which a clip of `3`
leaves unfilled. Each curve is scaled to its peak.
```

```{figure} _static/hole_values_dark.png
:alt: The distribution of the pixels of the holes, by their value in the smoothed image in units of its noise. Most are in a peak just above zero, within the distribution of the sky outside the floor, which is centred on zero and has little beyond three times the noise either side. A long tail reaches down to twelve times the noise below zero. The fifth of the hole pixels below minus three is marked as left unfilled, and the rest as filled.
:figclass: only-dark
:width: 100%

The hole pixels of the same image at a scale of `8`, by their value in the
smoothed image. Most sit within the noise of the sky outside the floor (line),
and are filled. The tail to the left is the negative bowls, which a clip of `3`
leaves unfilled. Each curve is scaled to its peak.
```

## Choosing a clip

A clip of `3` is a reasonable start, as noise rarely gets that low. The table
gives the share of the hole pixels that each clip leaves unfilled in the same
image. The share falls slowly as the clip rises, because the bowls are deep.

| Scale | Clip of `2` | `3` | `4` | `5` |
| ----- | ----------- | --- | --- | --- |
| `8`   | 26%         | 20% | 15% | 11% |
| `16`  | 44%         | 35% | 28% | 22% |
| `32`  | 29%         | 25% | 22% | 20% |
| `64`  | 28%         | 25% | 22% | 20% |

With a clip of `3` the masks of this image are 1% to 3% smaller at scales of `8`
to `64`, and unchanged at a scale of `0` and from `92` up. A second image has no
bowls, and its masks change by only 11 pixels in all.

A clip of `0` leaves unfilled every hole pixel below zero, which is close to
half of them at a scale of `8`. The clip must be `0` or above.

## Limits

- There is one noise value per scale for the whole image. If the noise varies
  across the image, as it does after a primary beam correction, ordinary noise
  can be left unfilled in the noisy parts, and shallow bowls can be filled in
  the quiet parts.
- The noise is measured outside the flood floor, so it changes when the floor
  does. With `--convolve-first-flood-bias-factor`, a lower floor makes the masks
  bigger overall, but a few pixels can also drop out of them.
