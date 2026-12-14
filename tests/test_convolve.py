from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import TYPE_CHECKING

import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import binary_fill_holes

from eye_patch import convolve
from eye_patch.convolve import convolve_image_by_scale
from eye_patch.flood_fill import _flood_fill
from eye_patch.masking import create_mask_from_fits
from eye_patch.naming import FITSMaskNames
from eye_patch.options import MaskingOptions

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

SHAPE = (100, 100)


def test_fits_masking_convolve_first(fits_dir):
    """A basic check to see if the convolve first algorithm is working, where
    working be no errors mate"""
    masking_options = MaskingOptions(
        use_mac=True,
        seed_clip=0.5,
        convolve_first=True,
    )
    names = create_mask_from_fits(
        fits_image_path=fits_dir / "image.fits",
        fits_bkg_path=None,
        fits_rms_path=None,
        masking_options=masking_options,
    )

    assert isinstance(names, FITSMaskNames)
    assert names.scale_mask_fits is not None
    assert names.scale_mask_fits.exists()
    assert names.signal_fits is None
    assert names.mask_fits is None

    mask_data = fits.getdata(names.scale_mask_fits)
    assert mask_data.dtype.kind == "f", "A bool mask cannot be written to FITS"
    valid = np.sum(mask_data)
    assert valid == np.prod(SHAPE)


def _disk_centroid(image: np.ndarray) -> tuple[float, float]:
    """Intensity weighted centroid of the positive pixels in an image"""
    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
    weights = np.clip(image, 0.0, None)
    return (
        float(np.sum(yy * weights) / np.sum(weights)),
        float(np.sum(xx * weights) / np.sum(weights)),
    )


@pytest.mark.parametrize("scale", [1, 2, 3, 4, 8, 16])
def test_convolve_image_by_scale_is_not_shifted(scale: int) -> None:
    """Small scales used to crash, and even sized opening filters and kernels
    shifted the convolved image (and so the mask) away from the source"""
    yy, xx = np.mgrid[:128, :128]
    image = (((xx - 64) ** 2 + (yy - 64) ** 2) <= 15**2).astype(np.float32)

    convolved = convolve_image_by_scale(image_data=image, scale=scale)

    assert convolved.shape == image.shape
    assert convolved.dtype == image.dtype
    assert np.allclose(_disk_centroid(image=convolved), (64.0, 64.0), atol=0.1)


def test_fits_masking_convolve_first_sorts_scales(
    fits_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The convolve first approach also assigns bits in ascending scale order"""
    masking_options = MaskingOptions(
        use_mac=True,
        seed_clip=0.5,
        convolve_first=True,
        multiscale_scales=(4, 0),
    )
    with caplog.at_level(logging.WARNING, logger="eye-patch"):
        create_mask_from_fits(
            fits_image_path=fits_dir / "image.fits",
            fits_bkg_path=None,
            fits_rms_path=None,
            masking_options=masking_options,
        )
    assert any("ascending order" in record.message for record in caplog.records)


def test_fits_masking_convolve_first_with_nan(fits_dir: Path) -> None:
    """A single NaN pixel used to make the entire convolved image NaN, leaving
    that scale with an empty mask"""
    image_path = fits_dir / "image.fits"
    image = np.ones(SHAPE)
    image[50, 50] = np.nan
    fits.writeto(image_path, image, overwrite=True)

    masking_options = MaskingOptions(
        use_mac=True,
        seed_clip=0.5,
        convolve_first=True,
        multiscale_scales=(0, 4),
    )
    names = create_mask_from_fits(
        fits_image_path=image_path,
        fits_bkg_path=None,
        fits_rms_path=None,
        masking_options=masking_options,
    )

    assert names.scale_mask_fits is not None
    mask_data = fits.getdata(names.scale_mask_fits)
    assert np.all(np.isfinite(mask_data))
    # The second scale is the second bit
    scale_four = (mask_data.astype(int) & 2) > 0
    assert np.mean(scale_four) > 0.9


def test_fits_masking_convolve_first_will_not_replace_an_existing_mask(
    fits_dir: Path,
) -> None:
    """The convolve first approach also refuses to replace an existing mask"""
    existing = fits_dir / "image.scalemask.fits"
    fits.writeto(existing, np.full(SHAPE, 7.0))

    with pytest.raises(FileExistsError, match="already exists"):
        create_mask_from_fits(
            fits_image_path=fits_dir / "image.fits",
            masking_options=MaskingOptions(convolve_first=True),
        )

    assert np.all(fits.getdata(existing) == 7.0)


def test_fits_masking_convolve_first_threads(fits_dir: Path) -> None:
    """The mask does not depend on how many scales are processed at once"""
    rng = np.random.default_rng(seed=1)
    image = rng.normal(size=(200, 200)).astype(np.float32)
    image[80:120, 80:120] += 20.0
    image[30:33, 150:153] += 50.0
    header = fits.getheader(fits_dir / "image.fits")

    masks = []
    for threads in (1, 3):
        image_path = fits_dir / f"threads{threads}.fits"
        fits.writeto(image_path, data=image, header=header)
        names = create_mask_from_fits(
            fits_image_path=image_path,
            masking_options=MaskingOptions(
                convolve_first=True,
                seed_clip=1.2,
                flood_clip=0.5,
                mac_box_size=50,
                multiscale_scales=(0, 4, 8, 16),
                convolve_first_threads=threads,
            ),
        )
        assert names.scale_mask_fits is not None
        masks.append(fits.getdata(names.scale_mask_fits))

    assert np.any(masks[0] > 0), "Nothing was masked, so nothing is compared"
    assert len(np.unique(masks[0])) > 2, "Only one scale was masked"
    np.testing.assert_array_equal(masks[0], masks[1])


def test_fits_masking_convolve_first_threads_must_be_positive(fits_dir: Path) -> None:
    """Without a thread no scale would be processed"""
    with pytest.raises(AssertionError, match="threads"):
        create_mask_from_fits(
            fits_image_path=fits_dir / "image.fits",
            masking_options=MaskingOptions(
                convolve_first=True, convolve_first_threads=0
            ),
        )


def test_fits_masking_convolve_first_threads_keep_context(
    fits_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each scale sees the context of the caller, which is how the log messages
    of a scale reach a workflow manager"""
    caller: ContextVar[str] = ContextVar("caller", default="unset")
    caller.set("the caller")
    seen: dict[int, str] = {}

    def record_context(base_image, _fits_header, scale, **_):
        seen[scale] = caller.get()
        return np.zeros(base_image.shape, dtype=bool)

    monkeypatch.setattr(convolve, "_create_convolved_scale_mask", record_context)

    create_mask_from_fits(
        fits_image_path=fits_dir / "image.fits",
        masking_options=MaskingOptions(
            convolve_first=True,
            multiscale_scales=(0, 4, 8),
            convolve_first_threads=3,
        ),
    )

    assert seen == {0: "the caller", 4: "the caller", 8: "the caller"}


def _ring_image(inside: float) -> NDArray[np.float32]:
    """Noise with a bright ring of emission around a disk offset by ``inside``"""
    rng = np.random.default_rng(seed=2)
    image = rng.normal(size=(200, 200)).astype(np.float32)
    yy, xx = np.mgrid[:200, :200]
    radius = np.hypot(yy - 100, xx - 100)
    image[(radius >= 25) & (radius < 40)] += 20.0
    image[radius < 25] += inside
    return image


def _ring_masks(
    image: NDArray[np.float32],
    header: fits.Header,
    scale: int,
    negative_clip: float | None,
) -> NDArray[np.bool]:
    return convolve._create_convolved_scale_mask(
        base_image=image,
        fits_header=header,
        scale=scale,
        masking_options=MaskingOptions(
            convolve_first=True,
            seed_clip=1.2,
            flood_clip=0.025,
            mac_box_size=50,
            convolve_first_fill_holes_negative_clip=negative_clip,
        ),
    )


def _disk(radius: float) -> NDArray[np.bool]:
    yy, xx = np.mgrid[:200, :200]
    disk: NDArray[np.bool] = np.hypot(yy - 100, xx - 100) < radius
    return disk


def _ring() -> NDArray[np.bool]:
    return _disk(radius=38) & ~_disk(radius=27)


@pytest.mark.parametrize("scale", [0, 8])
def test_convolve_first_fill_holes_negative_clip_leaves_a_bowl_unfilled(
    beam_fits_header: fits.Header, scale: int
) -> None:
    """A deep negative bowl inside a ring of emission is a hole of the flood floor.
    By default it is filled, but with the option it is left out of the mask"""
    image = _ring_image(inside=-6.0)

    filled = _ring_masks(image, beam_fits_header, scale, negative_clip=None)
    unfilled = _ring_masks(image, beam_fits_header, scale, negative_clip=3.0)

    assert np.mean(filled[_disk(radius=20)]) > 0.99
    assert np.mean(unfilled[_disk(radius=20)]) < 0.01
    assert np.mean(filled[_ring()]) > 0.99
    assert np.mean(unfilled[_ring()]) > 0.99


@pytest.mark.parametrize("scale", [0, 8])
def test_convolve_first_fill_holes_negative_clip_still_fills_noise(
    beam_fits_header: fits.Header, scale: int
) -> None:
    """A hole of noise inside a ring of emission is still filled with the option,
    as little of it is significantly negative"""
    image = _ring_image(inside=0.0)

    filled = _ring_masks(image, beam_fits_header, scale, negative_clip=None)
    unfilled = _ring_masks(image, beam_fits_header, scale, negative_clip=3.0)

    assert np.mean(filled[_disk(radius=20)]) > 0.99
    assert np.mean(unfilled[_disk(radius=20)]) > 0.9


@pytest.mark.parametrize("scale", [0, 8])
def test_convolve_first_fill_holes_negative_clip_large_is_the_default(
    beam_fits_header: fits.Header, scale: int
) -> None:
    """No pixel is below an enormous negative clip, so every hole is filled"""
    image = _ring_image(inside=-6.0)

    filled = _ring_masks(image, beam_fits_header, scale, negative_clip=None)
    very_large = _ring_masks(image, beam_fits_header, scale, negative_clip=1e6)

    np.testing.assert_array_equal(filled, very_large)


@pytest.mark.parametrize("scale", [0, 8])
def test_convolve_first_fill_holes_negative_clip_ignores_blanked_pixels(
    beam_fits_header: fits.Header, scale: int
) -> None:
    """Blanked pixels are zero by the time a scale is masked. They are not noise, so
    are left out of it. Otherwise the noise of a mostly blanked image is zero, and
    every negative pixel of a hole of noise is left unfilled"""
    inner = slice(100, 300)
    masks = {}
    for inside in (0.0, -6.0):
        blanked_image = np.zeros((400, 400), dtype=np.float32)
        blanked_image[inner, inner] = _ring_image(inside=inside)
        masks[inside] = _ring_masks(
            blanked_image, beam_fits_header, scale, negative_clip=3.0
        )[inner, inner]

    assert np.mean(masks[0.0][_disk(radius=20)]) > 0.9
    assert np.mean(masks[-6.0][_disk(radius=20)]) < 0.01
    assert np.mean(masks[-6.0][_ring()]) > 0.99


def test_convolve_first_fill_holes_negative_clip_drops_a_floor_patch_in_a_negative_hole() -> (
    None
):
    """A patch of the flood floor inside a negative hole joins the island around it
    through the filled hole. Once the hole is left unfilled the patch is on its own,
    and without a seed it drops out of the flood fill"""
    ring = _disk(radius=40) & ~_disk(radius=25)
    patch = _disk(radius=3)
    flood_floor = ring | patch
    filled_floor = binary_fill_holes(input=flood_floor)

    unfilled_floor = convolve._leave_negative_holes_unfilled(
        base_image=_ring_image(inside=-6.0),
        scale=0,
        flood_floor=flood_floor,
        filled_floor=filled_floor,
        negative_clip=3.0,
    )

    filled = _flood_fill(seed_mask=ring, floor_mask=filled_floor)
    unfilled = _flood_fill(seed_mask=ring, floor_mask=unfilled_floor)
    assert np.all(filled[patch])
    assert not np.any(unfilled[patch])
    assert np.all(unfilled[ring])


def test_convolve_first_fill_holes_negative_clip_without_holes_does_not_convolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The image is only smoothed again for a scale whose flood floor has holes"""

    def convolved_again(**_: object) -> None:
        pytest.fail("The image was convolved without a hole to judge")

    monkeypatch.setattr(convolve, "convolve_image_by_scale", convolved_again)
    flood_floor = _disk(radius=40)

    filled_floor = convolve._leave_negative_holes_unfilled(
        base_image=_ring_image(inside=-6.0),
        scale=8,
        flood_floor=flood_floor,
        filled_floor=flood_floor,
        negative_clip=3.0,
    )

    np.testing.assert_array_equal(filled_floor, flood_floor)


@pytest.mark.parametrize("outside", [0.0, -1.0])
def test_convolve_first_fill_holes_negative_clip_without_noise_fills_every_hole(
    caplog: pytest.LogCaptureFixture, outside: float
) -> None:
    """Without noise outside the flood floor no pixel is known to be negative, so
    every hole stays filled. There is none when those pixels are all blanked, or
    all share one value"""
    ring = _disk(radius=40) & ~_disk(radius=25)
    image = np.where(ring, 1.0, outside).astype(np.float32)
    filled_floor = binary_fill_holes(input=ring)

    with caplog.at_level(logging.WARNING, logger="eye-patch"):
        result = convolve._leave_negative_holes_unfilled(
            base_image=image,
            scale=0,
            flood_floor=ring,
            filled_floor=filled_floor,
            negative_clip=3.0,
        )

    np.testing.assert_array_equal(result, filled_floor)
    assert any("no noise" in record.message for record in caplog.records)


def test_fits_masking_convolve_first_negative_clip_must_not_be_negative(
    fits_dir: Path,
) -> None:
    """Below a negative clip are pixels above zero, which are not negative at all"""
    with pytest.raises(AssertionError, match="convolve_first_fill_holes_negative_clip"):
        create_mask_from_fits(
            fits_image_path=fits_dir / "image.fits",
            masking_options=MaskingOptions(
                convolve_first=True, convolve_first_fill_holes_negative_clip=-1.0
            ),
        )


def _halo_mask(
    header: fits.Header,
    scale: int,
    bias_factor: float | None,
    flood_clip: float = 0.025,
    blanked_beyond: float | None = None,
) -> NDArray[np.bool]:
    """The mask of a bright compact source inside a faint, wide halo. The image may
    be blanked beyond some radius of the source, which by the time a scale is masked
    is a surround of zeros"""
    rng = np.random.default_rng(seed=5)
    image = rng.normal(size=(200, 200)).astype(np.float32)
    yy, xx = np.mgrid[:200, :200]
    radius_squared = (yy - 100) ** 2 + (xx - 100) ** 2
    image += 20.0 * np.exp(-radius_squared / (2 * 6.0**2))
    image += 1.0 * np.exp(-radius_squared / (2 * 30.0**2))
    if blanked_beyond is not None:
        image[radius_squared > blanked_beyond**2] = 0.0
    return convolve._create_convolved_scale_mask(
        base_image=image,
        fits_header=header,
        scale=scale,
        masking_options=MaskingOptions(
            convolve_first=True,
            seed_clip=1.2,
            flood_clip=flood_clip,
            mac_box_size=50,
            convolve_first_flood_bias_factor=bias_factor,
        ),
    )


@pytest.mark.parametrize("scale", [8, 16])
def test_flood_bias_factor_of_one_is_the_default(
    beam_fits_header: fits.Header, scale: int
) -> None:
    """A factor of 1 leaves the zero point of the flood floor at zero, which is where
    it is without the option"""
    default = _halo_mask(beam_fits_header, scale, bias_factor=None)
    with_factor = _halo_mask(beam_fits_header, scale, bias_factor=1.0)

    assert np.any(default)
    np.testing.assert_array_equal(default, with_factor)


@pytest.mark.parametrize("scale", [8, 16])
def test_flood_bias_factor_reaches_fainter_emission(
    beam_fits_header: fits.Header, scale: int
) -> None:
    """A lower floor grows the island further into the faint halo, and only adds to it"""
    one = _halo_mask(beam_fits_header, scale, bias_factor=1.0)
    half = _halo_mask(beam_fits_header, scale, bias_factor=0.5)

    assert np.all(half[one])
    assert np.sum(half) > 1.1 * np.sum(one)


@pytest.mark.parametrize("scale", [8, 16])
def test_flood_bias_factor_keeps_the_flood_clip(
    beam_fits_header: fits.Header, scale: int
) -> None:
    """The minimum absolute clip is still added to the lowered floor, so a higher
    flood clip grows the island less far"""
    low = _halo_mask(beam_fits_header, scale, bias_factor=0.5, flood_clip=0.0)
    high = _halo_mask(beam_fits_header, scale, bias_factor=0.5, flood_clip=0.3)

    assert np.all(low[high])
    assert np.sum(high) < 0.9 * np.sum(low)


def test_flood_bias_factor_leaves_the_native_scale_alone(
    beam_fits_header: fits.Header,
) -> None:
    """The native scale has no open filter, so has no bias"""
    default = _halo_mask(beam_fits_header, 0, bias_factor=None)
    with_factor = _halo_mask(beam_fits_header, 0, bias_factor=0.5)

    np.testing.assert_array_equal(default, with_factor)


@pytest.mark.parametrize("scale", [8, 16])
def test_flood_bias_factor_with_a_blanked_surround(
    beam_fits_header: fits.Header, scale: int
) -> None:
    """Blanked pixels are zero in the filtered image, which is above a floor that
    has been lowered below zero. Were they to join the floor they would close around
    the sky, and all of it would be filled as a hole. They keep the floor that they
    have without the option, so the island grows as it does in an image without them"""
    default = _halo_mask(beam_fits_header, scale, bias_factor=None, blanked_beyond=80)
    one = _halo_mask(beam_fits_header, scale, bias_factor=1.0, blanked_beyond=80)
    lowered = _halo_mask(beam_fits_header, scale, bias_factor=0.75, blanked_beyond=80)

    assert np.any(default)
    np.testing.assert_array_equal(default, one)
    assert np.all(lowered[default])
    assert np.sum(default) < np.sum(lowered) < 2 * np.sum(default)


def test_flood_bias_factor_at_the_edge_of_the_image(
    beam_fits_header: fits.Header,
) -> None:
    """The convolution pads the image with zeros, which pulls the noise along the
    edge of the filtered image towards zero. A floor lowered by the same amount
    everywhere would at a low factor be below all of the edge, which closes around
    the image and has all of it filled as a hole. The floor is lowered by less there"""
    lowered = _halo_mask(beam_fits_header, 16, bias_factor=0.2)

    assert np.any(lowered)
    assert np.sum(lowered) < 0.25 * lowered.size


def test_valid_sky_share() -> None:
    """The share of the kernel on valid sky is all of it far from an edge, about
    half of it on an edge of the image or of a blanked region, and about a quarter
    in a corner. The pixel under the centre of the kernel puts each a little above
    that. Blanked pixels have no share at all"""
    scale = 16
    kernel = convolve._scale_kernel(scale=scale, dtype=np.float32)
    half_size = kernel.shape[0] // 2
    edge = kernel[half_size:].sum() / kernel.sum()
    corner = kernel[half_size:, half_size:].sum() / kernel.sum()
    assert 0.5 < edge < 0.6
    assert 0.25 < corner < 0.35

    image = np.ones((101, 101), dtype=np.float32)
    share = convolve._valid_sky_share(base_image=image, scale=scale)
    assert share.shape == image.shape
    assert np.all((share >= 0) & (share <= 1))
    assert np.isclose(share[50, 50], 1.0, atol=1e-5)
    assert np.isclose(share[0, 50], edge, atol=1e-5)
    assert np.isclose(share[50, 100], edge, atol=1e-5)
    assert np.isclose(share[0, 0], corner, atol=1e-5)

    image[:, :40] = 0.0
    share = convolve._valid_sky_share(base_image=image, scale=scale)
    assert np.all(share[:, :40] == 0)
    assert np.isclose(share[50, 40], edge, atol=1e-5)
    assert np.isclose(share[50, 70], 1.0, atol=1e-5)


def _noise_with_a_disk(radius: float) -> NDArray[np.float32]:
    """Noise with a bright disk of emission of some radius, which may be 0"""
    rng = np.random.default_rng(seed=3)
    image = rng.normal(size=(256, 256)).astype(np.float32)
    yy, xx = np.mgrid[:256, :256]
    image[np.hypot(yy - 128, xx - 128) < radius] += 5.0
    return image


def _open_filter_bias(image: NDArray[np.float32], scale: int) -> float:
    """The bias of the open filter on an image at a scale"""
    return convolve._open_filter_bias(
        base_image=image,
        convolved_image=convolve_image_by_scale(image_data=image, scale=scale),
    )


@pytest.mark.parametrize("scale", [4, 8, 16])
def test_open_filter_bias_measures_the_noise_and_ignores_emission(scale: int) -> None:
    """The open filter pulls noise below zero. Its level is measured from the sky
    below the flood level, so emission over half of the image barely moves it, while
    it moves the median of the filtered image by more than the bias itself"""
    noise = _noise_with_a_disk(radius=0)
    half_emission = _noise_with_a_disk(radius=104)
    noise_median = np.median(convolve_image_by_scale(image_data=noise, scale=scale))
    median_with_emission = np.median(
        convolve_image_by_scale(image_data=half_emission, scale=scale)
    )

    bias = _open_filter_bias(noise, scale)

    assert bias < 0
    assert np.isclose(bias, noise_median, rtol=0.01)
    assert abs(_open_filter_bias(half_emission, scale) - bias) < 0.1 * abs(bias)
    assert abs(median_with_emission - noise_median) > abs(bias)


@pytest.mark.parametrize("scale", [4, 8, 16])
def test_open_filter_bias_ignores_blanked_pixels(scale: int) -> None:
    """Blanked pixels are zero by the time a scale is masked. They are not sky, and
    would otherwise put the median of a mostly blanked image at zero"""
    image = _noise_with_a_disk(radius=60)
    blanked_image = np.zeros((512, 512), dtype=np.float32)
    blanked_image[128:384, 128:384] = image

    bias = _open_filter_bias(image, scale)

    assert bias < 0
    assert abs(_open_filter_bias(blanked_image, scale) - bias) < 0.1 * abs(bias)


@pytest.mark.parametrize("flood_clip", [0.025, 1.5])
def test_flood_bias_factor_without_a_bias_leaves_the_floor(
    beam_fits_header: fits.Header,
    caplog: pytest.LogCaptureFixture,
    flood_clip: float,
) -> None:
    """A flat image has no bias to measure. With a low flood clip no pixel is below
    the floor, and with a high one those that are do not sit below zero. Either way
    the floor is not shifted"""
    image = np.ones((100, 100), dtype=np.float32)
    with caplog.at_level(logging.WARNING, logger="eye-patch"):
        default, with_factor = [
            convolve._create_convolved_scale_mask(
                base_image=image,
                fits_header=beam_fits_header,
                scale=8,
                masking_options=MaskingOptions(
                    convolve_first=True,
                    seed_clip=0.5,
                    flood_clip=flood_clip,
                    convolve_first_flood_bias_factor=bias_factor,
                ),
            )
            for bias_factor in (None, 0.5)
        ]

    np.testing.assert_array_equal(default, with_factor)
    assert any("no bias" in record.message for record in caplog.records)


def test_fits_masking_convolve_first_flood_bias_factor_must_be_positive(
    fits_dir: Path,
) -> None:
    """At a factor of 0 the zero point of the flood floor is the middle of the noise"""
    with pytest.raises(AssertionError, match="convolve_first_flood_bias_factor"):
        create_mask_from_fits(
            fits_image_path=fits_dir / "image.fits",
            masking_options=MaskingOptions(
                convolve_first=True, convolve_first_flood_bias_factor=0.0
            ),
        )


def test_open_filter_bias_is_small_where_the_open_filter_does_little() -> None:
    """At a scale of 1 the open filter changes nothing, so the noise stays centred on
    zero. The sky at or below zero is then half of the noise, and its median is well
    below the centre, while the bias is close to zero"""
    rng = np.random.default_rng(seed=6)
    image = rng.normal(size=(256, 256)).astype(np.float32)
    filtered = convolve_image_by_scale(image_data=image, scale=1)
    spread = float(np.std(filtered))

    bias = convolve._open_filter_bias(base_image=image, convolved_image=filtered)

    assert np.median(filtered[filtered <= 0]) < -0.5 * spread
    assert abs(bias) < 0.1 * spread
