"""Create per-scale clean masks by first convolving the image to each scale, which
is the ``convolve_first`` option"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_fill_holes, grey_opening
from scipy.signal import fftconvolve

from eye_patch.erosion import (
    _sort_scales,
    _wsclean_scale_to_sigma,
    create_multi_scale_erosion,
)
from eye_patch.flood_fill import _flood_fill
from eye_patch.logging import logger
from eye_patch.mac import minimum_absolute_clip_threshold
from eye_patch.naming import (
    FITSMaskNames,
    check_output_fits,
    create_fits_mask_names,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import DTypeLike, NDArray

    from eye_patch.options import MaskingOptions

# The number of pixels that the bias of the open filter is measured from
_BIAS_SAMPLE_SIZE = 2_000_000


def _scale_kernel(scale: int, dtype: DTypeLike) -> NDArray[np.floating]:
    """The Gaussian kernel that an image is convolved with to reach a scale. It is
    the Gaussian that wsclean forms for the scale, and is not normalised.

    Args:
        scale (int): The scale, in pixels, above 0
        dtype (DTypeLike): The data type of the kernel, which is that of the image

    Returns:
        NDArray[np.floating]: The two-dimensional kernel, with an odd number of pixels a side
    """
    # Use the same Gaussian that wsclean forms for this scale, matttee
    sigma = _wsclean_scale_to_sigma(scale=scale)
    fwhm = sigma * 2.0 * np.sqrt(2.0 * np.log(2.0))

    logger.info(f"Generating gaussian kernel for {scale=} {fwhm=:.3f} {sigma=:.3f}")

    # Sample the kernel at unit pixel spacing out to 2.5 sigma either side. An
    # odd number of pixels keeps the kernel centred so the image is not shifted
    half_size = max(1, int(np.ceil(2.5 * sigma)))
    x = np.arange(-half_size, half_size + 1)

    # Form the 2d image grid here, ya sea dog
    distance_squared = x[None, :] ** 2 + x[:, None] ** 2
    kernel: NDArray[np.floating] = np.exp(-(distance_squared / (2 * sigma**2))).astype(
        dtype
    )
    return kernel


def convolve_image_by_scale(
    image_data: NDArray[np.floating], scale: int, open_filter: bool = True
) -> NDArray[np.floating]:
    """Generate a convolved version of the input image based on some convolved scale.
    Note that here the scale refers to the scales used by wsclean, which (via radler)
    forms the Gaussian kernel of a scale with:

    >> sigma = 3 / 16 * scale

    which is a FWHM of about 0.44 times the scale.

    Also note that the initial stage of this function is to first apply an 'open' filter,
    which preprocessed the image by using a set of minimum and maximum operations. This
    attempts to separate out emission at different scales before subsequent convolution.
    This feels counter productive, but is done to avoid confusion type effocts with
    convolving scales.

    Args:
        image_data (NDArray[np.floating]): The imaged to be convolved
        scale (int): The pixel scale to smooth with
        open_filter (bool, optional): Apply the open filter before the convolution. Without it the noise of the convolved image stays centred on zero. Defaults to True.

    Returns:
        NDArray[np.floating]: Smoother version of the input image
    """

    # A grey opening is a minimum then maximum filter, but correctly handles
    # the filter origin so even sized scales do not shift the image
    if open_filter:
        logger.info("Computing the open filter image")
        image_data = grey_opening(
            input=image_data, size=(scale,) * image_data.ndim, mode="wrap"
        )

    logger.info(f"Convoling with {scale=}")
    kernel = _scale_kernel(scale=scale, dtype=image_data.dtype)

    # Make sure the ships match dimensions
    kernel = kernel.reshape(image_data.shape[:-2] + kernel.shape)
    logger.info(f"{image_data.shape=} {kernel.shape=}")
    image_convolved: NDArray[np.floating] = fftconvolve(image_data, kernel, mode="same")
    return image_convolved


def _median_absolute_deviation_std(values: NDArray[np.floating]) -> float:
    """The standard deviation of normally distributed values, estimated from their
    median absolute deviation so that emission has little effect on it"""
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def _leave_negative_holes_unfilled(
    base_image: NDArray[np.floating],
    scale: int,
    flood_floor: NDArray[np.bool],
    filled_floor: NDArray[np.bool],
    negative_clip: float,
) -> NDArray[np.bool]:
    """Take out of a filled flood floor the hole pixels that are significantly
    negative at this scale. They are judged on the image smoothed by the Gaussian of
    the scale without the open filter, as the open filter pulls the noise negative.
    The noise is that of the smoothed image outside the flood floor. Blanked pixels,
    which are zero in the image, are left out of it. Should there be no noise to
    estimate, every hole stays filled.

    Args:
        base_image (NDArray[np.floating]): The two-dimensional image at its native resolution. It is not modified.
        scale (int): The scale, in pixels. A scale of 0 uses the image at its native resolution.
        flood_floor (NDArray[np.bool]): The pixels above the flood clip, before its holes are filled
        filled_floor (NDArray[np.bool]): The flood floor with its holes filled
        negative_clip (float): Hole pixels below minus this many times the noise of the smoothed image are not filled

    Returns:
        NDArray[np.bool]: The filled flood floor without the significantly negative hole pixels
    """
    # Without a hole there is nothing to leave unfilled, which saves the convolution
    holes = filled_floor & ~flood_floor
    if not np.any(holes):
        logger.info(f"{scale=}: the flood floor has no holes")
        return filled_floor

    smoothed = (
        convolve_image_by_scale(image_data=base_image, scale=scale, open_filter=False)
        if scale > 0
        else base_image
    )

    # Blanked pixels are zero by now. They are not noise, and would lower the estimate
    outside_floor = smoothed[~flood_floor & (base_image != 0)]
    noise = (
        _median_absolute_deviation_std(values=outside_floor)
        if outside_floor.size > 0
        else 0.0
    )
    if not noise > 0:
        logger.warning(
            f"{scale=}: no noise could be estimated outside the flood floor, so every hole is filled"
        )
        return filled_floor

    unfilled = holes & (smoothed < -negative_clip * noise)
    logger.info(
        f"{scale=}: leaving {np.sum(unfilled)} of {np.sum(holes)} hole pixels unfilled, below {-negative_clip} x {noise=:.3g}"
    )
    return filled_floor & ~unfilled


def _open_filter_bias(
    base_image: NDArray[np.floating], convolved_image: NDArray[np.floating]
) -> float:
    """The level that the open filter pulls the noise of an image to, once it is
    filtered and convolved to a scale. The open filter takes the maximum of minimums,
    which pulls noise below zero, increasingly so at larger scales.

    It is measured from the filtered image at or below zero. That is sky which holds
    little emission, however much of the image the emission covers. Its median would
    be too low, as the sky is cut off at zero, and by far when the bias is small.
    The bias is instead the centre of that sky: the level that is the median of the
    values around it, out to zero on one side and as far on the other.

    Blanked pixels, which are zero in the image, are left out. A large image is
    sampled on a coarser grid, which is plenty for a median.

    Args:
        base_image (NDArray[np.floating]): The two-dimensional image at its native resolution. It is not modified.
        convolved_image (NDArray[np.floating]): ``base_image`` open filtered and convolved to a scale above 0

    Returns:
        float: The bias, in the units of the convolved image. It is 0 should the noise not sit below zero.
    """
    step = max(1, int(np.sqrt(convolved_image.size / _BIAS_SAMPLE_SIZE)))
    sample = convolved_image[::step, ::step]
    sky = np.sort(sample[(sample <= 0) & (base_image[::step, ::step] != 0)])
    if sky.size == 0:
        return 0.0

    # The centre lies between the median of all of the sky and zero. The values
    # around a level below the centre have a median above that level, so bisect
    low, high = float(sky[sky.size // 2]), 0.0
    for _ in range(40):
        level = 0.5 * (low + high)
        first = int(np.searchsorted(sky, 2.0 * level, side="right"))
        if first < sky.size and sky[(first + sky.size) // 2] > level:
            low = level
        else:
            high = level

    # The centre was above every level tried, so the noise is not below zero
    return 0.0 if high == 0.0 else 0.5 * (low + high)


def _valid_sky_share(
    base_image: NDArray[np.floating], scale: int
) -> NDArray[np.floating]:
    """The share of the kernel of a scale that lies on valid sky, for every pixel.
    Blanked pixels, which are zero in the image, are not valid sky, and nor is
    anything beyond the edge of the image, which the convolution pads with zeros.

    Where part of the kernel lies off valid sky the convolved image is pulled
    towards zero, and so is its noise. That noise sits at this share of the bias of
    the open filter (see ``_open_filter_bias``), so a floor that is lowered by a
    share of the bias has to be lowered by that much less there. Otherwise the edge
    of the image, and the edge of any blanked region, are above the floor, and a
    floor that closes around the sky has the whole of it filled as a hole.

    The share is set to zero on the blanked pixels themselves, which leaves their
    floor as it is. A blanked region is zero in the convolved image, not noise, and
    is above any floor that is below zero.

    Args:
        base_image (NDArray[np.floating]): The two-dimensional image at its native resolution. It is not modified.
        scale (int): The scale, in pixels, above 0

    Returns:
        NDArray[np.floating]: The share, from 0 to 1, with the shape of the image
    """
    valid = base_image != 0
    kernel = _scale_kernel(scale=scale, dtype=base_image.dtype)
    share: NDArray[np.floating] = fftconvolve(
        valid.astype(base_image.dtype), kernel, mode="same"
    )
    share /= kernel.sum()

    # The transform leaves rounding errors either side of the limits
    np.clip(share, 0.0, 1.0, out=share)
    share[~valid] = 0.0
    return share


def _flood_bias_shift(
    base_image: NDArray[np.floating],
    convolved_image: NDArray[np.floating],
    scale: int,
    bias_factor: float,
) -> float:
    """The shift that lowers the flood level of a scale above 0 towards the noise of
    the filtered image. The noise sits a bias below zero (see ``_open_filter_bias``),
    and the zero point of the floor is moved to ``bias_factor`` times the size of the
    bias above it. A factor of 1 is zero itself, so shifts nothing.

    The shift is added to the flood level, so the minimum absolute clip still raises
    the floor beside deep negatives. It is the shift where the kernel of the scale
    lies wholly on valid sky, and is less elsewhere (see ``_valid_sky_share``).

    Args:
        base_image (NDArray[np.floating]): The two-dimensional image at its native resolution. It is not modified.
        convolved_image (NDArray[np.floating]): ``base_image`` open filtered and convolved to the scale
        scale (int): The scale, in pixels, above 0
        bias_factor (float): The number of times the size of the bias that the zero point of the floor is above the noise

    Returns:
        float: The shift to add to the flood level on valid sky, which is negative for a factor below 1
    """
    bias = _open_filter_bias(base_image=base_image, convolved_image=convolved_image)
    if not bias < 0:
        logger.warning(
            f"{scale=}: no bias of the open filter could be measured, so the flood floor is not shifted"
        )
        return 0.0

    shift = (1.0 - bias_factor) * bias
    logger.info(
        f"{scale=}: open filter {bias=:.3g}, flood floor shifted by {shift:.3g}"
    )
    return shift


def _create_convolved_scale_mask(
    base_image: NDArray[np.floating],
    fits_header: fits.Header,
    scale: int,
    masking_options: MaskingOptions,
) -> NDArray[np.bool]:
    """Create the clean mask for a single scale of the convolve first approach. The
    image is convolved to the scale, seeded and flood filled using the minimum
    absolute clip, and then eroded by the restoring beam convolved to the scale.

    Args:
        base_image (NDArray[np.floating]): The two-dimensional image at its native resolution. It is not modified.
        fits_header (fits.Header): Header of the image, used to construct the beam shape for the erosion
        scale (int): The scale, in pixels, to construct the clean mask for. A scale of 0 uses the image at its native resolution.
        masking_options (MaskingOptions): Options to use throughout the convolve and erosion process

    Returns:
        NDArray[np.bool]: The clean mask for this scale
    """
    logger.info(f"Processing {scale=}")

    # Image at native scale does not need to be convolved. Nothing below
    # modifies the image in place, so no copy is needed
    convolved_image = (
        convolve_image_by_scale(image_data=base_image, scale=scale)
        if scale > 0
        else base_image
    )

    box_size = masking_options.mac_box_size + scale

    # The seed and flood masks share the same base clipping level
    mac_threshold = minimum_absolute_clip_threshold(
        image=convolved_image,
        box_size=box_size,
        adaptive_max_depth=masking_options.mac_adaptive_max_depth,
        adaptive_box_step=masking_options.mac_adaptive_step_factor,
        adaptive_skew_delta=masking_options.mac_adaptive_skew_delta,
    )
    positive_mask = convolved_image > (mac_threshold * masking_options.seed_clip)

    flood_clip = masking_options.flood_clip
    if scale == 0 and flood_clip < 0.8:
        logger.warning(f"{flood_clip=}, too low for {scale=}. Setting to 0.8")
        flood_clip = 0.8

    # The floor follows the minimum absolute clip. Optionally, at scales above 0, it
    # is also lowered by a share of the bias that the open filter puts on the noise
    flood_level = mac_threshold * flood_clip
    bias_factor = masking_options.convolve_first_flood_bias_factor
    if scale > 0 and bias_factor is not None:
        shift = _flood_bias_shift(
            base_image=base_image,
            convolved_image=convolved_image,
            scale=scale,
            bias_factor=bias_factor,
        )
        # Nothing shifts at a factor of 1, which saves the convolution. Elsewhere
        # the shift follows how much of the kernel is on valid sky
        if shift != 0:
            flood_level += shift * _valid_sky_share(base_image=base_image, scale=scale)

    flood_floor = convolved_image > flood_level
    flood_floor_mask = binary_fill_holes(input=flood_floor)

    # By default every hole is filled. Optionally the pixels of a hole that are
    # significantly negative at this scale are left out
    if masking_options.convolve_first_fill_holes_negative_clip is not None:
        flood_floor_mask = _leave_negative_holes_unfilled(
            base_image=base_image,
            scale=scale,
            flood_floor=flood_floor,
            filled_floor=flood_floor_mask,
            negative_clip=masking_options.convolve_first_fill_holes_negative_clip,
        )

    # Ensure positive only pixels. useful (necessary?) at larger scales bridging
    # across negative pixels
    positive_dilated_mask = _flood_fill(
        seed_mask=positive_mask, floor_mask=flood_floor_mask
    )

    scale_mask: NDArray[np.bool] = (
        create_multi_scale_erosion(
            mask=positive_dilated_mask,
            fits_header=fits_header,
            scale=scale,
            minimum_response=masking_options.beam_shape_erode_minimum_response,
            scale_is_fwhm=masking_options.beam_shape_erode_scales_as_fwhm,
        )
        == 1
    )
    return scale_mask


# TODO: This needs some specific unit tests
def create_convolved_erosion_mask(
    fits_image_path: Path,
    masking_options: MaskingOptions,
    overwrite: bool = False,
) -> FITSMaskNames:
    """Create a per-scale clean mask by smoothing the input image to some scale, and then
    applying a reverse flood fill with the minimum absolute clip statistic. After the initial
    mask per scale is constructed a binary erosion is then performed to further refine the mask.

    The scales are independent of one another, and ``convolve_first_threads`` of them
    are processed at once.

    Args:
        fits_image_path (Path): The path to the FITS image to load.
        masking_options (MaskingOptions): Options to use throughout the convolve and erosion process.
        overwrite (bool, optional): Replace the output should it already exist, with a warning. It is checked before the image is read (see ``check_output_fits``). Defaults to False.

    Raises:
        FileExistsError: Raised when the output already exists and ``overwrite`` is False

    Returns:
        FITSMaskNames: Clean mask written to a FITS file. Should multiple scales be specified they are encoded bitwise per pixel.
    """
    mask_names = create_fits_mask_names(fits_image=fits_image_path)
    assert mask_names.scale_mask_fits is not None
    check_output_fits(
        output_fits=mask_names.scale_mask_fits,
        overwrite=overwrite,
        input_fits=(fits_image_path,),
    )

    logger.info(f"Getting image data from {fits_image_path=}")
    with fits.open(fits_image_path) as fits_image:
        fits_header = fits_image[0].header
        base_image = fits_image[0].data

    original_shape = base_image.shape

    base_image = np.squeeze(base_image)
    assert len(base_image.shape) == 2, (
        f"The shape of data is {original_shape}, and can not be converted to a two-dimensional image"
    )

    # A single blanked pixel would turn an entire convolved image into NaNs
    non_finite = ~np.isfinite(base_image)
    if np.any(non_finite):
        logger.warning(f"Setting {np.sum(non_finite)} non-finite pixels to zero")
        base_image = np.where(non_finite, 0.0, base_image).astype(base_image.dtype)

    scales = _sort_scales(
        scales=[0]
        if masking_options.multiscale_scales is None
        else masking_options.multiscale_scales
    )
    logger.info(f"Will be processing {scales=}")

    threads = masking_options.convolve_first_threads
    assert threads >= 1, f"{threads=}, but should be at least 1"
    logger.info(f"Processing up to {threads} scales at once")

    # Below a negative clip are pixels above zero, which are not negative at all
    negative_clip = masking_options.convolve_first_fill_holes_negative_clip
    assert negative_clip is None or negative_clip >= 0, (
        f"convolve_first_fill_holes_negative_clip={negative_clip}, but should be at least 0"
    )

    # At or below 0 the zero point of the flood floor is within the noise
    bias_factor = masking_options.convolve_first_flood_bias_factor
    assert bias_factor is None or bias_factor > 0, (
        f"convolve_first_flood_bias_factor={bias_factor}, but should be above 0"
    )

    create_scale_mask = partial(
        _create_convolved_scale_mask,
        base_image,
        fits_header,
        masking_options=masking_options,
    )
    output_mask = np.zeros(base_image.shape, dtype=np.float32)

    # The filters release the GIL, so the scales do run at once. Each thread is
    # given a copy of the context of the caller, which is needed for the logging
    with ThreadPoolExecutor(max_workers=threads) as executor:
        futures = {
            executor.submit(copy_context().run, create_scale_mask, scale=scale): index
            for index, scale in enumerate(scales)
        }
        # Each scale mask is packed and released as soon as it is ready, to save memory
        for future in as_completed(futures):
            index = futures.pop(future)
            output_mask[future.result()] += 2**index
            del future

    logger.info(f"Writing {mask_names.scale_mask_fits}")
    fits.writeto(
        filename=mask_names.scale_mask_fits,
        header=fits_header,
        data=output_mask.reshape(original_shape),
        overwrite=overwrite,
    )
    return FITSMaskNames(scale_mask_fits=mask_names.scale_mask_fits)
