"""
easyspec color_composite module.

Helpers of cleaning.generate_colored_image(): reading the band images, repairing bad columns and saturated stars, removing the stars
with PSF photometry, normalizing and stretching the bands, mixing them with arbitrary colors, and saving the result (png or fits). Users normally do not need to call these
functions directly.
"""

from pathlib import Path
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from scipy import ndimage
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

from .. import data_io


VALID_COLOR_MODES = ("channels", "preserve")
VALID_BAND_SCALINGS = ("separate", "exposure")


VALID_STRETCHES = ("asinh", "log", "linear")


def read_band_images(images):
    """
    Band images from file paths (reduced frames saved by cleaning.save_fits_files() or any fits image) or 2D arrays.
    Returns names, data arrays, variance arrays (None if unknown), masks (None if unknown) and headers (None for arrays).
    """
    names, data, variances, masks, headers = [], [], [], [], []
    for index, image in enumerate(images):
        if isinstance(image, (str, Path)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                frame, variance, mask, header = data_io.read_reduced_frame(str(image))
            names.append(str(Path(image).resolve()))
            data.append(np.asarray(frame, dtype=float))
            variances.append(None if variance is None else np.asarray(variance, dtype=float))
            masks.append(mask)
            headers.append(header)
        else:
            array = np.asarray(image, dtype=float)
            if array.ndim != 2:
                raise ValueError(f"Image {index} is not a 2D array (shape {array.shape}).")
            names.append(f"image_{index}")
            data.append(array)
            variances.append(None)
            masks.append(None)
            headers.append(None)
    return names, data, variances, masks, headers


def fit_stars_with_psf(name, data, variance, mask, header, saturation_level=None, fwhm=None, verbose=True):
    """
    PSF fit of the stars of one band, by easyspec.photometry.psf_photometry() (empirical PSF). Nothing is subtracted here: the stars to
    remove are chosen later (those found in all bands, see match_stars_in_all_bands()) and subtracted by subtract_stars().
    Returns a dictionary with the table of stars ("table": x, y in 0-based pixels, flux...), the PSF model ("psf_model",
    "psf_stamp_size"), the FWHM in pixels ("fwhm"), the saturation level used ("saturation_level") and the bad pixels ("bad_pixels").
    """
    from ..photometry.photometry import photometry
    from ..photometry import aux_photometry
    if variance is None:
        variance = np.clip(data, 0, None) + 1.0
    if mask is None:
        mask = np.zeros(data.shape, dtype=np.uint8)
    image = aux_photometry.Image(name=Path(name).name, data=data.copy(), variance=variance, mask=mask,
                                 header=header if header is not None else fits.Header(),
                                 saturation_level=saturation_level if saturation_level is not None else np.inf,
                                 exposure_time=float(header.get("EXPTIME", 1.0)) if header is not None else 1.0)
    if saturation_level is None and header is not None and "SATURATE" in header:
        image.saturation_level = 0.85*float(header["SATURATE"])*float(header.get("GAIN", 1.0))
    phot = photometry()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tables = phot.psf_photometry([image], fwhm=fwhm if fwhm is not None else "auto", plot=False, verbose=verbose)
    return {"table": tables[0], "psf_model": image.extra["psf_model"], "psf_stamp_size": image.extra["psf_stamp_size"],
            "fwhm": image.fwhm or 3.0, "saturation_level": image.saturation_level, "bad_pixels": image.bad_pixels,
            "variance": variance}


def match_stars_in_all_bands(positions, radius):
    """
    Stars found in all bands. positions: one (N, 2) array of (x, y) per band, all in the pixels of the reference image. A star of the
    first band is kept if every other band has a star within 'radius' pixels that is, in turn, closest to it (mutual nearest
    neighbours). Returns, for each band, the indices (in that band's list) of the common stars, in the same order in all bands.
    """
    from scipy.spatial import cKDTree
    positions = [np.where(np.isfinite(np.asarray(xy, dtype=float)), np.asarray(xy, dtype=float), 1e12).reshape(-1, 2)
                 for xy in positions]
    reference = positions[0]
    empty = [np.array([], dtype=int) for _ in positions]
    if any(len(xy) == 0 for xy in positions):
        return empty
    reference_tree = cKDTree(reference)
    keep = np.ones(len(reference), dtype=bool)
    matches = [np.arange(len(reference))]
    for other in positions[1:]:
        distance, index = cKDTree(other).query(reference, distance_upper_bound=radius)
        found = np.isfinite(distance)
        index = np.where(found, index, 0)
        _, back = reference_tree.query(other[index])                    # the nearest reference star of that star
        found &= back == np.arange(len(reference))
        keep &= found
        matches.append(index)
    return [match[keep] for match in matches]


def star_model_from_table(table, psf_model, stamp_size, shape):
    """
    Image of the PSF models of the stars of a psf_photometry() table (columns x, y and flux, in 0-based pixels).
    """
    model = np.zeros(shape, dtype=float)
    half = int(stamp_size)//2
    for x, y, flux in zip(np.asarray(table["x"], dtype=float), np.asarray(table["y"], dtype=float), np.asarray(table["flux"], dtype=float)):
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(flux)):
            continue
        column, row = int(round(x)), int(round(y))
        x1, x2 = max(column - half, 0), min(column + half + 1, shape[1])
        y1, y2 = max(row - half, 0), min(row + half + 1, shape[0])
        if x1 >= x2 or y1 >= y2:
            continue
        grid_y, grid_x = np.mgrid[y1:y2, x1:x2]
        model[y1:y2, x1:x2] += psf_model.evaluate(grid_x, grid_y, flux, x, y)
    return model


def subtract_stars(data, fit, selected):
    """
    Image without the selected stars (indices in fit["table"], from match_stars_in_all_bands()) and the pixels where the subtraction
    cannot be trusted: saturated stars (whose cores are clipped), enlarged by 3 FWHM, and the cores of bright stars where the residual is
    much larger than the noise (including a 5% uncertainty of the PSF model), enlarged by 1 FWHM. They are filled later by
    fill_unreliable_pixels(), with the same mask in all bands. Returns (residual image, unreliable pixels).
    """
    variance = fit["variance"]
    model = star_model_from_table(fit["table"][np.asarray(selected, dtype=int)], fit["psf_model"], fit["psf_stamp_size"], data.shape)
    residual = data - model
    fwhm_pixels = fit["fwhm"]
    noise = np.sqrt(np.clip(variance, 0, None) + (0.05*model)**2)
    # only the saturated or bad pixels under the removed stars (a star that is not removed is left as it is)
    saturated = ((data >= fit["saturation_level"]) | fit["bad_pixels"]) & (model > 0)
    bright_cores = (model > 5*np.sqrt(np.clip(variance, 1e-12, None))) & (np.abs(residual) > 3*noise)
    unreliable = (ndimage.binary_dilation(saturated, iterations=max(int(round(3*fwhm_pixels)), 1))
                  | ndimage.binary_dilation(bright_cores, iterations=max(int(round(fwhm_pixels)), 1)))
    return residual, unreliable


def fill_unreliable_pixels(bands, unreliable, smoothing_sigma, seed=0, inside=None):
    """
    Replace the unreliable pixels (the same in all bands, so that the filled patches have consistent colors) by the surrounding image
    (normalized Gaussian interpolation) plus noise with the local scatter of the image. 'inside' (optional) is the region with data: the
    unreliable pixels without data (NaN, e.g. saturated cores set to NaN by the reduction) inside it are filled too.
    """
    random = np.random.default_rng(seed)
    filled_bands = []
    for band in bands:
        good = (~unreliable & np.isfinite(band)).astype(float)
        values = np.where(good > 0, band, 0.0)
        weight = np.maximum(ndimage.gaussian_filter(good, smoothing_sigma), 1e-6)
        smooth = ndimage.gaussian_filter(values, smoothing_sigma)/weight
        local_scatter = np.sqrt(np.clip(ndimage.gaussian_filter(np.where(good > 0, (band - smooth)**2, 0.0), smoothing_sigma)/weight, 0, None))
        filled = band.copy()
        replace = unreliable & (np.isfinite(band) if inside is None else inside)
        filled[replace] = smooth[replace] + random.normal(0.0, 1.0, np.count_nonzero(replace))*local_scatter[replace]
        filled_bands.append(filled)
    return filled_bands


def sky_statistics(image, excluded=None):
    """Sigma-clipped median and standard deviation of the finite pixels of an image (the sky level and its noise per pixel)."""
    good = np.isfinite(image) if excluded is None else (np.isfinite(image) & ~excluded)
    values = image[good]
    if values.size == 0:
        return 0.0, 1.0
    if values.size > 1_000_000:
        values = values[::values.size//1_000_000 + 1]
    _, median, standard_deviation = sigma_clipped_stats(values, sigma=3.0, maxiters=5)
    return float(median), float(max(standard_deviation, 1e-12))


def noise_of(values, background, background_rms):
    """Noise per pixel for a given level: the noise of the sky plus the photon noise of the light above it (scaled from the sky)."""
    return background_rms*np.sqrt(1 + np.clip(values - background, 0, None)/max(abs(background), background_rms, 1e-12))


def bright_blank_groups(image, background, background_rms, minimum_boundary_in_sigmas=20.0):
    """
    Groups of pixels without data (NaN) surrounded by bright pixels: saturated stars and their trails whose pixels were set to NaN by the
    reduction (e.g. pixels equal to the BLANK value of the raw files, which is often the top of the analog-to-digital converter). Groups
    with sky around them (gaps between CCDs, regions without data, bad pixels) are not included.
    Returns the mask of these groups and the brightest pixel around each group.
    """
    blank = ~np.isfinite(image)
    groups = np.zeros(image.shape, dtype=bool)
    maxima = []
    labels, number_of_groups = ndimage.label(blank)
    if number_of_groups == 0:
        return groups, maxima
    for index, region in enumerate(ndimage.find_objects(labels), start=1):
        box = (slice(max(region[0].start - 3, 0), region[0].stop + 3), slice(max(region[1].start - 3, 0), region[1].stop + 3))
        group = labels[box] == index
        boundary = ndimage.binary_dilation(group, iterations=2) & ~blank[box]
        if not np.any(boundary):
            continue
        values = image[box][boundary]
        # 90th percentile, not the median: a long trail has mostly sky around it, but the core of the star is bright
        if np.percentile(values, 90) - background < minimum_boundary_in_sigmas*background_rms:
            continue
        groups[box] |= group
        maxima.append(float(values.max()))
    return groups, maxima


def estimate_saturation_level(image, header=None):
    """
    Saturation level of an image, in its own units. From the SATURATE keyword (times GAIN if the image was converted to electrons) when
    present; otherwise from the data: saturated pixels pile up at the same value (the top of the analog-to-digital converter, slightly
    spread by the flat field), which shows as a peak at the bright end of the histogram. If the saturated pixels were set to NaN by the
    reduction (no pile), the level is found from the brightest pixels around the groups of NaN pixels of the stars. Returns None if the
    image has no saturated pixels.
    """
    if header is not None and "SATURATE" in header:
        level = float(header["SATURATE"])
        if str(header.get("BUNIT", "")).strip().lower().startswith("electron") or header.get("GAINCORR", False):
            level *= float(header.get("GAIN", 1.0))
        return 0.95*level
    values = image[np.isfinite(image)]
    values = values[values > 0]
    if values.size < 100:
        return None
    top = values.max()
    bright = values[values >= max(np.percentile(values, 90), top/50)]
    level = None
    background, background_rms = sky_statistics(image)
    if bright.size >= 20 and top > bright.min():
        edges = np.geomspace(bright.min(), top*1.0001, int(np.log(top*1.0001/bright.min())/np.log(1.01)) + 2)    # 1% wide bins
        counts, edges = np.histogram(bright, bins=edges)
        # a pile: many pixels in one bin, many more than in the bins just below it (the wings of the stars decrease smoothly) ...
        candidates = []
        for index in range(len(counts)):
            below = counts[max(index - 6, 0):max(index - 2, 0)]
            reference = np.median(below) if below.size else 0
            if counts[index] >= 20 and counts[index] >= 3*max(reference, 1):
                candidates.append(index)
        # ... at the top of the histogram: the saturated pixels are the brightest ones (only the spread of the pile itself, a few per
        # cent, is above it). A pile with many brighter pixels is something else (e.g. the plateau of a bright extended source).
        for index in sorted(candidates, key=lambda i: -counts[i]):
            first = index
            while first > 0 and counts[first - 1] >= 0.3*counts[index]:
                first -= 1                                              # lower edge of a pile spread over several bins
            if edges[first] < 0.5*top or edges[first] - background < 50*background_rms:
                continue                                                # not at the top, or the sky itself
            pile = np.count_nonzero((bright >= edges[first]) & (bright < 1.15*edges[index + 1]))
            if np.count_nonzero(bright >= 1.15*edges[index + 1]) <= 0.5*pile:
                level = 0.98*edges[first]
                break
    if level is None:
        _, maxima = bright_blank_groups(image, background, background_rms)
        if maxima:
            level = 0.9*float(np.median(maxima))
    return level


def saturated_pixel_mask(image, saturation_level, background, background_rms):
    """Saturated pixels: pixels at or above the saturation level, and groups of NaN pixels with bright pixels around them."""
    saturated = bright_blank_groups(image, background, background_rms)[0]
    if saturation_level is not None:
        with np.errstate(invalid="ignore"):
            saturated |= np.isfinite(image) & (image >= saturation_level)
    return saturated


def nan_median_filter(profile, window):
    """Running median of a 1D profile (odd window), ignoring NaN values."""
    half = window//2
    padded = np.pad(np.asarray(profile, dtype=float), half, mode="edge")
    stack = np.lib.stride_tricks.sliding_window_view(padded, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(stack, axis=1)


def find_bad_lines(image, saturated=None, block_size=256, minimum_in_sigmas=10.0, minimum_fraction_of_noise=1.0, window=9,
                   spike_length=400):
    """
    Bad columns and rows of the CCD (e.g. charge traps, which make whole columns darker or brighter than their neighbours and that the
    flat field cannot correct, since they depend on the signal). A column is bad when its median differs from the median of the
    neighbouring columns by more than minimum_in_sigmas times the scatter of these differences (over all columns) and by more than
    minimum_fraction_of_noise times the noise of one pixel, by about the same amount all along it (diffraction spikes and the unsaturated
    ends of the trails of bright stars fade away from the star, and are not bad columns). The test is done on the whole column and on
    blocks of block_size rows (a trap can affect only part of a column: then at least two consecutive blocks); the same for the rows. The saturated stars, and the rows and
    columns through them up to spike_length pixels away (diffraction spikes and trails), are not used.
    Returns the mask of the bad pixels and the lists of bad columns and bad rows.
    """
    excluded = np.zeros(image.shape, dtype=bool)
    if saturated is not None and np.any(saturated):
        excluded = ndimage.binary_dilation(saturated, iterations=5)
        for region in ndimage.find_objects(ndimage.label(saturated)[0]):
            # the widest part of each saturated region (its core) and the spikes along its rows and columns
            rows, columns = region
            core = saturated[region]
            row_widths, column_widths = core.sum(axis=1), core.sum(axis=0)
            centre_row = rows.start + int(np.argmax(row_widths))
            centre_column = columns.start + int(np.argmax(column_widths))
            half_width = int(min(row_widths.max(), column_widths.max())//2) + 3
            excluded[max(centre_row - half_width, 0):centre_row + half_width + 1,
                     max(centre_column - spike_length, 0):centre_column + spike_length + 1] = True
            excluded[max(centre_row - spike_length, 0):centre_row + spike_length + 1,
                     max(centre_column - half_width, 0):centre_column + half_width + 1] = True
    data = np.where(np.isfinite(image) & ~excluded, image, np.nan)
    background, background_rms = sky_statistics(data)
    bad = np.zeros(image.shape, dtype=bool)
    found = {}
    for axis, name in ((0, "columns"), (1, "rows")):
        work = data if axis == 0 else data.T
        bad_view = bad if axis == 0 else bad.T
        length = work.shape[0]
        starts = list(range(0, length - block_size//2, block_size)) or [0]
        bounds = [(0, length)] + [(start, starts[index + 1] if index + 1 < len(starts) else length) for index, start in enumerate(starts)] \
            if length > 1.5*block_size else [(0, length)]
        lines = set()
        block_flags = []                                                # (start, stop, flagged lines) of the blocks
        for start, stop in bounds:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                profile = np.nanmedian(work[start:stop], axis=0)
            # lines mostly excluded (saturated stars, spikes) in this block are not tested
            minimum_fraction = 0.25 if stop - start == length else 0.5
            profile[np.isfinite(work[start:stop]).sum(axis=0) < minimum_fraction*(stop - start)] = np.nan
            if np.count_nonzero(np.isfinite(profile)) < 3*window:
                continue
            deviation = profile - nan_median_filter(profile, window)
            scatter = 1.4826*np.nanmedian(np.abs(deviation - np.nanmedian(deviation)))
            threshold = max(minimum_in_sigmas*scatter, minimum_fraction_of_noise*background_rms)
            flagged = np.flatnonzero(np.isfinite(deviation) & (np.abs(deviation) > threshold))
            if flagged.size == 0 or flagged.size > 0.05*profile.size:
                continue                                                # nothing, or not narrow defects: a structure of the image
            # a defect of the CCD is about the same all along the line, while the diffraction spikes and the unsaturated part of the trails
            # of bright stars fade away from the star: the deviation must have the same sign and at least 30% of its value in 80% of the
            # pieces of 32 pixels of the block where it can be measured
            pieces = []
            for piece_start in range(start, stop - 15, 32):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    piece = np.nanmedian(work[piece_start:min(piece_start + 32, stop)], axis=0)
                if np.any(np.isfinite(piece)):
                    pieces.append(piece - nan_median_filter(piece, window))
            if not pieces:
                continue
            pieces = np.array(pieces)[:, flagged]
            measured = np.isfinite(pieces)
            agree = measured & (np.nan_to_num(pieces)*np.sign(deviation[flagged])[None, :] >= 0.3*np.abs(deviation[flagged])[None, :])
            consistent = (agree.sum(axis=0) >= 0.8*measured.sum(axis=0)) & (measured.sum(axis=0) >= max(2, minimum_fraction*len(pieces)))
            flagged = flagged[consistent]
            if stop - start == length:
                bad_view[:, flagged] = True                             # the whole line
                lines.update(int(line) for line in flagged)
            else:
                block_flags.append((start, stop, set(int(line) for line in flagged)))
        # a defect found in blocks only (part of a line, e.g. after a charge trap) must cover at least two consecutive blocks: shorter
        # features are parts of the image (e.g. the spikes of bright stars)
        for index, (start, stop, flagged) in enumerate(block_flags):
            neighbours = set()
            for other_start, other_stop, other_flagged in block_flags:
                if other_stop == start or other_start == stop:
                    neighbours |= other_flagged
            for line in flagged & neighbours:
                bad_view[start:stop, line] = True
                lines.add(line)
        found[name] = sorted(lines)
    # the pixels next to a bad line are often affected too near bright stars (the charge lost by a trap depends on the signal, and
    # combined images were shifted): they are replaced as well
    if found["columns"] or found["rows"]:
        in_columns = np.zeros(image.shape, dtype=bool)
        in_columns[:, found["columns"]] = True
        in_rows = np.zeros(image.shape, dtype=bool)
        in_rows[found["rows"], :] = True
        bad = ndimage.binary_dilation(bad & in_columns, structure=np.ones((1, 3), dtype=bool)) \
            | ndimage.binary_dilation(bad & in_rows, structure=np.ones((3, 1), dtype=bool))
    found["columns"] = sorted(set(found["columns"]) | {c + d for c in found["columns"] for d in (-1, 1) if 0 <= c + d < image.shape[1]})
    found["rows"] = sorted(set(found["rows"]) | {r + d for r in found["rows"] for d in (-1, 1) if 0 <= r + d < image.shape[0]})
    return bad, found["columns"], found["rows"]


def fill_bad_lines(image, bad, columns, rows, seed=0):
    """
    Bad columns (rows) replaced, row by row (column by column), by a linear interpolation between the nearest good pixels on both sides,
    plus noise like that of the image. Stars crossed by a bad column keep their shape.
    """
    random = np.random.default_rng(seed)
    background, background_rms = sky_statistics(image, bad)[0], pixel_noise(image, bad)
    filled = image.copy()
    for axis, lines in ((0, columns), (1, rows)):
        if not lines:
            continue
        work = filled if axis == 0 else filled.T
        bad_view = bad if axis == 0 else bad.T
        for line_index in range(work.shape[0]):
            bad_here = np.flatnonzero(bad_view[line_index])
            if bad_here.size == 0:
                continue
            line = work[line_index]
            good = ~bad_view[line_index] & np.isfinite(line)
            positions = np.flatnonzero(good)
            if positions.size < 2:
                continue
            # only short gaps (a few lines) between good pixels are interpolated
            right = np.searchsorted(positions, bad_here)
            usable = (right > 0) & (right < positions.size)
            usable[usable] &= positions[right[usable]] - positions[right[usable] - 1] <= 8
            usable |= (right == 0) | (right == positions.size)
            targets = bad_here[usable]
            values = np.interp(targets, positions, line[positions])
            line[targets] = values + random.normal(0.0, 1.0, targets.size)*0.7*noise_of(values, background, background_rms)
    return filled


def saturation_replacement_mask(image, saturated, saturation_level, background, background_rms, maximum_extension=600, margin=1):
    """
    Pixels of the saturated stars to be replaced: the saturated pixels, the pixels next to them with almost no signal (the readout of
    saturated columns undershoots) or without data, and the bleeding trails (the charge that overflows along the columns, or rows, of the
    CCD), extended beyond the saturated pixels while they differ from the pixels beside them (but not through a star: the light of a star
    also spreads to the sides of the trail, the charge of a trail does not); everything enlarged by 'margin' pixels (the pixels just below
    saturation are not linear).
    """
    finite = np.isfinite(image)
    near = ndimage.binary_dilation(saturated, iterations=3) & ~saturated
    dead_threshold = 0.05*saturation_level if saturation_level is not None else background + 5*background_rms
    with np.errstate(invalid="ignore"):
        dead = near & (~finite | ~(image > dead_threshold))
    replace = saturated | dead
    labels, _ = ndimage.label(ndimage.binary_dilation(saturated, iterations=1))
    for label_index, region in enumerate(ndimage.find_objects(labels), start=1):
        component = labels[region] == label_index
        replace[region] |= ndimage.binary_fill_holes(component & replace[region])     # dead or wrapped pixels inside the core
        rows, columns = np.nonzero(component & saturated[region])
        if rows.size == 0:
            continue
        rows, columns = rows + region[0].start, columns + region[1].start
        vertical = np.ptp(rows) >= np.ptp(columns)
        along, across = (rows, columns) if vertical else (columns, rows)
        # width of the region at each position along the trail: the core of the star is its widest part
        positions = np.arange(along.min(), along.max() + 1)
        widths = np.bincount(along - along.min(), minlength=positions.size)
        core_along = positions[int(np.argmax(widths))]
        core_radius = 0.6*widths.max() + 1
        outside_core = np.abs(along - core_along) > core_radius
        if np.count_nonzero(outside_core) < 3:
            continue                                                    # no trail: a round saturated core only
        # the trail: as wide as the saturated pixels outside the core, plus 1 pixel on each side
        length = image.shape[0] if vertical else image.shape[1]
        width = image.shape[1] if vertical else image.shape[0]
        low = max(int(np.floor(np.percentile(across[outside_core], 2))) - 1, 0)
        high = min(int(np.ceil(np.percentile(across[outside_core], 98))) + 2, width)
        if high - low < 1:
            continue

        def line_at(position):
            return image[position] if vertical else image[:, position]

        # extend the trail beyond the saturated pixels, while it differs from the pixels beside it (bright charge or dead pixels)
        start, stop = int(along.min()), int(along.max())
        for direction in (-1, 1):
            position, steps = (start if direction < 0 else stop) + direction, 0
            while 0 <= position < length and steps < maximum_extension:
                line = line_at(position)
                sides = np.r_[line[max(low - 6, 0):low], line[high:high + 6]]
                sides = sides[np.isfinite(sides)]
                far = np.r_[line[max(low - 16, 0):max(low - 8, 0)], line[high + 8:high + 16]]
                far = far[np.isfinite(far)]
                inside = line[low:high]
                if sides.size == 0:
                    break
                if np.any(np.isfinite(inside)) and np.nanmax(np.abs(inside - np.median(sides))) <= 5*background_rms:
                    break
                if far.size and np.median(sides) - np.median(far) > 2*background_rms:
                    break                                               # a star (or its wings) across the trail
                position, steps = position + direction, steps + 1
            if direction < 0:
                start = max(position, 0)
            else:
                stop = min(position, length - 1)
        if vertical:
            replace[start:stop + 1, low:high] = True
        else:
            replace[low:high, start:stop + 1] = True
    if margin:
        replace = ndimage.binary_dilation(replace, iterations=margin)
    return replace


def harmonic_fill(image, unknown, known, default):
    """
    Values of the 'unknown' pixels interpolated smoothly from the 'known' pixels around them: solution of the Laplace equation inside the
    unknown region, with the known pixels as boundary values (pixels neither known nor unknown are ignored). Unlike an interpolation line
    by line, it follows the light in all directions (e.g. a star partly hidden by a trail gives a blob, not a bar).
    Returns the values of the unknown pixels (in the order of np.nonzero(unknown)); 'default' where no known pixel is reachable.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    rows, columns = np.nonzero(unknown)
    number = rows.size
    if number == 0:
        return np.array([])
    index = np.full(unknown.shape, -1, dtype=np.int64)
    index[rows, columns] = np.arange(number)
    diagonal = np.zeros(number)
    right_side = np.zeros(number)
    matrix_rows, matrix_columns = [], []
    for d_row, d_column in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        neighbour_rows, neighbour_columns = rows + d_row, columns + d_column
        inside = (neighbour_rows >= 0) & (neighbour_rows < unknown.shape[0]) & (neighbour_columns >= 0) & (neighbour_columns < unknown.shape[1])
        neighbour_rows, neighbour_columns = np.where(inside, neighbour_rows, 0), np.where(inside, neighbour_columns, 0)
        is_unknown = inside & unknown[neighbour_rows, neighbour_columns]
        is_known = inside & known[neighbour_rows, neighbour_columns] & ~is_unknown
        diagonal += is_unknown | is_known
        right_side += np.where(is_known, np.nan_to_num(image[neighbour_rows, neighbour_columns]), 0.0)
        matrix_rows.append(np.flatnonzero(is_unknown))
        matrix_columns.append(index[neighbour_rows[is_unknown], neighbour_columns[is_unknown]])
    # each connected piece of the unknown region needs at least one known neighbour; the others get the default value
    labels, number_of_pieces = ndimage.label(unknown)
    piece_of = labels[rows, columns]
    touches = np.zeros(number_of_pieces + 1, dtype=bool)
    has_known_neighbour = diagonal > np.bincount(np.concatenate(matrix_rows), minlength=number)
    touches[np.unique(piece_of[has_known_neighbour])] = True
    solvable = touches[piece_of] & (diagonal > 0)
    result = np.full(number, float(default))
    if np.any(solvable):
        matrix_rows, matrix_columns = np.concatenate(matrix_rows), np.concatenate(matrix_columns)
        keep = solvable[matrix_rows] & solvable[matrix_columns]
        renumber = np.cumsum(solvable) - 1
        size = int(np.count_nonzero(solvable))
        matrix = coo_matrix((np.r_[diagonal[solvable], -np.ones(np.count_nonzero(keep))],
                             (np.r_[np.arange(size), renumber[matrix_rows[keep]]], np.r_[np.arange(size), renumber[matrix_columns[keep]]])),
                            shape=(size, size)).tocsr()
        result[solvable] = spsolve(matrix, right_side[solvable])
    return result


def pixel_noise(image, excluded=None):
    """Noise of one pixel, from the differences between neighbouring pixels (insensitive to gradients, halos and nebulae)."""
    difference = np.diff(np.where(np.isfinite(image) & (True if excluded is None else ~excluded), image, np.nan), axis=1)
    difference = difference[np.isfinite(difference)]
    if difference.size == 0:
        return 1.0
    return float(max(1.4826*np.median(np.abs(difference - np.median(difference)))/np.sqrt(2), 1e-12))


def moffat_profile(squared_radius, fwhm, beta):
    """Moffat profile with peak 1: (1 + r^2/alpha^2)^(-beta), with alpha given by the FWHM."""
    alpha = fwhm/(2*np.sqrt(2**(1/beta) - 1))
    return (1 + squared_radius/alpha**2)**(-beta)


def measure_star_shape(image, excluded, saturation_level=None, fwhm_guess=4.0, number_of_stars=40):
    """
    FWHM and Moffat beta of the stars of an image, from circular Moffat fits to bright, isolated and unsaturated stars (median of the
    fits). Returns (fwhm, beta); the FWHM guess and beta = 2.5 if no star could be fitted.
    """
    from scipy.optimize import least_squares
    background, background_rms = sky_statistics(image, excluded)
    unusable = excluded | ~np.isfinite(image)
    smooth = ndimage.gaussian_filter(np.where(unusable, background, image) - background, 1.0)
    size = 2*int(round(2*fwhm_guess)) + 1
    with np.errstate(invalid="ignore"):
        peaks = (smooth == ndimage.maximum_filter(smooth, size=size)) & (smooth > 50*background_rms)
    half = int(round(3*fwhm_guess)) + 2
    peaks &= ~ndimage.binary_dilation(unusable, iterations=half)
    peaks[:half], peaks[-half:], peaks[:, :half], peaks[:, -half:] = False, False, False, False
    rows, columns = np.nonzero(peaks)
    heights = smooth[rows, columns]
    if saturation_level is not None:
        keep = image[rows, columns] < 0.5*saturation_level
        rows, columns, heights = rows[keep], columns[keep], heights[keep]
    # isolated: no other peak brighter than 5% of it within 4 FWHM
    order = np.argsort(-heights)
    selected = []
    for index in order:
        distance = np.hypot(rows - rows[index], columns - columns[index])
        if np.any((distance > 0) & (distance < 4*fwhm_guess) & (heights > 0.05*heights[index])):
            continue
        selected.append(index)
        if len(selected) >= number_of_stars:
            break
    fwhm_values, beta_values = [], []
    for index in selected:
        row, column = rows[index], columns[index]
        stamp = image[row - half:row + half + 1, column - half:column + half + 1] - background
        grid_y, grid_x = np.mgrid[-half:half + 1, -half:half + 1]
        good = np.isfinite(stamp)
        sigma = noise_of(stamp[good] + background, background, background_rms)

        def residuals(parameters):
            amplitude, dx, dy, fwhm, beta, sky = parameters
            model = sky + amplitude*moffat_profile((grid_x[good] - dx)**2 + (grid_y[good] - dy)**2, fwhm, beta)
            return (stamp[good] - model)/sigma

        try:
            solution = least_squares(residuals, [stamp[half, half], 0, 0, fwhm_guess, 2.5, 0],
                                     bounds=([0, -2, -2, 0.5, 1.01, -np.inf], [np.inf, 2, 2, 5*fwhm_guess + 5, 10, np.inf]))
        except ValueError:
            continue
        amplitude, dx, dy, fwhm, beta, sky = solution.x
        if solution.success and 0.5 < fwhm < 5*fwhm_guess + 4.9 and 1.05 < beta < 9.9:
            fwhm_values.append(fwhm)
            beta_values.append(beta)
    if len(fwhm_values) < 3:
        return float(fwhm_guess), 2.5
    return float(np.median(fwhm_values)), float(np.median(beta_values))


def saturated_cores(saturated):
    """
    Centres and radii of the saturated cores of the stars inside one group of saturated pixels (a star, its trails and the other stars
    that the trails cross): the places where the group is widest (local maxima of the distance to its border) and clearly wider than the
    trail on both sides of them (a bulge), the widest first.
    """
    distance = ndimage.distance_transform_edt(np.pad(saturated, 1))[1:-1, 1:-1]
    largest = float(distance.max())
    if largest <= 0:
        return []
    rows_all, columns_all = np.nonzero(saturated)
    vertical = np.ptp(rows_all) >= np.ptp(columns_all)
    widths = saturated.sum(axis=1) if vertical else saturated.sum(axis=0)     # width of the group across the trail
    with np.errstate(invalid="ignore"):
        candidates = (distance == ndimage.maximum_filter(distance, size=5)) & (distance >= 1.0) & saturated
    rows, columns = np.nonzero(candidates)
    cores = []
    for index in np.argsort(-distance[rows, columns], kind="stable"):
        row, column, radius = rows[index], columns[index], float(distance[rows[index], columns[index]])
        if not all(np.hypot(row - other[1], column - other[0]) > radius + other[2] + 2 for other in cores):
            continue
        along = row if vertical else column
        width = widths[along]
        near = np.r_[np.arange(along - int(3*radius) - 3, along - int(1.5*radius) - 1), np.arange(along + int(1.5*radius) + 2,
                                                                                                along + int(3*radius) + 4)]
        near = near[(near >= 0) & (near < widths.size)]
        trail_width = float(np.median(widths[near])) if near.size else 0.0
        if cores and width < 1.4*trail_width + 2:
            continue                                                    # a wider part of the trail, not a star
        cores.append((float(column), float(row), radius))
    return cores


def neighbour_stars(rest, to_replace, usable, grid_x, grid_y, cores, fwhm, beta, background_rms, maximum_number=30):
    """
    Model of the unsaturated stars just outside the pixels to replace (within 3 FWHM of them), each fitted with a circular Moffat profile
    (the FWHM and beta of the band; amplitude, centre and local sky fitted to the usable pixels around it). Stars whose centre would fall
    on the pixels to replace, or too close to a saturated core, are not modelled.
    """
    from scipy.optimize import least_squares
    model = np.zeros(rest.shape)
    zone = ndimage.binary_dilation(to_replace, iterations=int(round(3*fwhm)) + 2) & usable
    if not np.any(zone):
        return model
    sky = float(np.percentile(rest[zone], 20))
    smooth = ndimage.gaussian_filter(np.where(usable, rest, sky), 1.0)
    size = 2*int(round(fwhm)) + 1
    peaks = (smooth == ndimage.maximum_filter(smooth, size=size)) & zone & (smooth - sky > 10*background_rms)
    rows, columns = np.nonzero(peaks)
    half = int(round(2*fwhm)) + 2
    for index in np.argsort(-smooth[rows, columns])[:maximum_number]:
        row, column = rows[index], columns[index]
        x0, y0 = grid_x[row, column], grid_y[row, column]
        if any(np.hypot(x0 - x, y0 - y) < radius + 2*fwhm for x, y, radius in cores):
            continue                                                    # residual wings of a saturated core, not a star
        stamp = (slice(max(row - half, 0), row + half + 1), slice(max(column - half, 0), column + half + 1))
        good = usable[stamp]
        if np.count_nonzero(good) < 12:
            continue
        values = (rest - model)[stamp][good]
        xs, ys = grid_x[stamp][good], grid_y[stamp][good]
        local_sky = float(np.percentile(values, 10))
        peak = max(float(smooth[row, column]) - local_sky, background_rms)

        def residuals(parameters):
            amplitude, dx, dy, level = parameters
            return values - level - amplitude*moffat_profile((xs - x0 - dx)**2 + (ys - y0 - dy)**2, fwhm, beta)

        try:
            solution = least_squares(residuals, [peak, 0.0, 0.0, local_sky], bounds=([0, -2, -2, -np.inf], [np.inf, 2, 2, np.inf]),
                                     loss="soft_l1", f_scale=3*background_rms)
        except ValueError:
            continue
        amplitude, dx, dy, _ = solution.x
        centre_row, centre_column = int(round(row + dy)), int(round(column + dx))
        if not (0 <= centre_row < rest.shape[0] and 0 <= centre_column < rest.shape[1]) or to_replace[centre_row, centre_column]:
            continue
        model += amplitude*moffat_profile((grid_x - x0 - dx)**2 + (grid_y - y0 - dy)**2, fwhm, beta)
    return model


def image_for_alignment(image, replace):
    """
    Copy of an image for the alignment, without its saturated stars and trails (set to the sky level): their flat or empty (NaN) cores
    and their trails make the stars found by the alignment unreliable, and the unsaturated stars are enough.
    """
    if replace is None or not np.any(replace):
        return image
    result = image.copy()
    result[replace] = sky_statistics(image, replace)[0]
    return result


def replace_saturated_stars(bands, replace, saturated, fwhms, betas, seed=0):
    """
    Saturated stars replaced by a model, with the same pixels replaced in all bands (so that the stars keep consistent colors). In each
    band, the saturated cores are fitted with circular Moffat profiles (FWHM of the unsaturated stars of that band; amplitude, beta and
    centre fitted to the unsaturated wings, outside the pixels to replace), and so are the unsaturated stars just outside the replaced
    pixels. The replaced pixels (cores and trails) are set to the model of these stars plus the rest of the image (the sky, the halos,
    other stars crossed by the trails...), interpolated smoothly from the pixels around them (harmonic_fill), plus noise. 'replace' and
    'saturated' are the masks of the pixels to replace and of the saturated pixels (union of all bands).
    Returns the new bands and a list with the fitted cores ((x, y, amplitude, beta) per star, per band).
    """
    from scipy.optimize import least_squares
    random = np.random.default_rng(seed)
    statistics = [(sky_statistics(band, replace)[0], pixel_noise(band, replace)) for band in bands]
    new_bands = [band.copy() for band in bands]
    fitted = [[] for _ in bands]
    blocked = ndimage.binary_dilation(replace, iterations=1)
    labels, _ = ndimage.label(replace)
    regions = ndimage.find_objects(labels)
    shape = replace.shape
    components = []
    for label_index, region in enumerate(regions, start=1):
        component = labels[region] == label_index
        cores = saturated_cores(component & saturated[region])
        components.append((region, component, [(x + region[1].start, y + region[0].start, radius) for x, y, radius in cores]))

    def box_around(region, cores, outer, extra=4):
        y1 = min([region[0].start - extra] + [int(y - r) - 1 for (_, y, _), r in zip(cores, outer)])
        y2 = max([region[0].stop + extra] + [int(y + r) + 2 for (_, y, _), r in zip(cores, outer)])
        x1 = min([region[1].start - extra] + [int(x - r) - 1 for (x, _, _), r in zip(cores, outer)])
        x2 = max([region[1].stop + extra] + [int(x + r) + 2 for (x, _, _), r in zip(cores, outer)])
        y1, x1, y2, x2 = max(y1, 0), max(x1, 0), min(y2, shape[0]), min(x2, shape[1])
        return (slice(y1, y2), slice(x1, x2)), np.mgrid[y1:y2, x1:x2].astype(float)

    for band_index, (band, new_band) in enumerate(zip(bands, new_bands)):
        background, background_rms = statistics[band_index]
        fwhm, beta = fwhms[band_index], betas[band_index]
        # 1) the saturated cores of each group, fitted together to the wings around them
        stars = []                                                      # (x, y, amplitude, beta, reach)
        for region, component, cores in components:
            if not cores:
                continue
            outer = [radius + 2 + max(5*fwhm, radius, 8.0) for _, _, radius in cores]
            box, (grid_y, grid_x) = box_around(region, cores, outer)
            data = band[box]
            usable = np.isfinite(data) & ~blocked[box]
            inside_annuli = np.zeros(data.shape, dtype=bool)
            for (x, y, radius), radius_out in zip(cores, outer):
                squared = (grid_x - x)**2 + (grid_y - y)**2
                inside_annuli |= squared <= radius_out**2
                usable &= squared >= (radius + 2)**2
            usable &= inside_annuli
            if np.count_nonzero(usable) < 8*len(cores) + 10:
                continue
            values = data[usable]
            sigma = noise_of(values, background, background_rms)
            xs, ys = grid_x[usable], grid_y[usable]
            local_sky = float(np.median(values[values <= np.percentile(values, 20)]))
            start, lower, upper = [local_sky], [-np.inf], [np.inf]
            for x, y, radius in cores:
                ring = usable & ((grid_x - x)**2 + (grid_y - y)**2 <= (radius + 2 + fwhm)**2)
                level = float(np.median(data[ring])) - local_sky if np.any(ring) else 10*background_rms
                amplitude = max(level, background_rms)/moffat_profile((radius + 2 + 0.5*fwhm)**2, fwhm, beta)
                shift = max(2.0, 0.3*radius)
                start += [amplitude, beta, 0.0, 0.0]
                lower += [0.0, 1.01, -shift, -shift]
                upper += [np.inf, 10.0, shift, shift]

            def residuals(parameters):
                model = np.full(values.shape, parameters[0])
                for star, (x, y, _) in enumerate(cores):
                    amplitude, star_beta, dx, dy = parameters[1 + 4*star:5 + 4*star]
                    model += amplitude*moffat_profile((xs - x - dx)**2 + (ys - y - dy)**2, fwhm, star_beta)
                return (values - model)/sigma

            try:
                solution = least_squares(residuals, start, bounds=(lower, upper), loss="soft_l1", f_scale=3.0, x_scale="jac",
                                         max_nfev=300)
            except ValueError:
                continue
            for star, (x, y, radius) in enumerate(cores):
                amplitude, star_beta, dx, dy = solution.x[1 + 4*star:5 + 4*star]
                # distance where the model falls below 0.1 times the noise of the sky
                alpha = fwhm/(2*np.sqrt(2**(1/star_beta) - 1))
                ratio = max(amplitude/(0.1*background_rms), 1.0)
                reach = min(alpha*np.sqrt(max(ratio**(1/star_beta) - 1, 0.0)), 1000.0)
                stars.append((x + dx, y + dy, float(amplitude), float(star_beta), reach))
                fitted[band_index].append((x + dx, y + dy, float(amplitude), float(star_beta)))
        # 2) the replaced pixels of each group: models of all the saturated stars that reach them and of the unsaturated stars beside them,
        # plus the rest of the image interpolated from the pixels around them
        for region, component, cores in components:
            box, (grid_y, grid_x) = box_around(region, cores, [radius + 2 for _, _, radius in cores], extra=int(round(3*fwhm)) + 6)
            data = band[box]
            star_model = np.zeros(data.shape)
            y1, y2, x1, x2 = box[0].start, box[0].stop, box[1].start, box[1].stop
            for x, y, amplitude, star_beta, reach in stars:
                dx = max(x1 - x, 0, x - (x2 - 1))
                dy = max(y1 - y, 0, y - (y2 - 1))
                if np.hypot(dx, dy) <= reach:
                    star_model += amplitude*moffat_profile((grid_x - x)**2 + (grid_y - y)**2, fwhm, star_beta)
            to_replace = np.zeros(data.shape, dtype=bool)
            to_replace[region[0].start - y1:region[0].stop - y1, region[1].start - x1:region[1].stop - x1] = component
            known = np.isfinite(data) & ~replace[box]
            # unsaturated stars next to the replaced pixels, whose light enters them (an interpolation would spread it as a smear)
            star_model += neighbour_stars(data - star_model, to_replace, known & ~blocked[box], grid_x, grid_y, cores, fwhm, beta,
                                          background_rms)
            rest = data - star_model
            values = star_model[to_replace] + harmonic_fill(rest, to_replace, known, background)
            new_band[box][to_replace] = values + random.normal(0.0, 1.0, values.size)*noise_of(values, background, background_rms)
    return new_bands, fitted


def format_ranges(values):
    """Sorted integers as ranges, e.g. [3, 4, 5, 9] -> "3-5, 9"."""
    values = sorted(values)
    groups, start = [], None
    for index, value in enumerate(values):
        if start is None:
            start = value
        if index == len(values) - 1 or values[index + 1] != value + 1:
            groups.append(f"{start}-{value}" if value != start else f"{value}")
            start = None
    return ", ".join(groups)


def per_band(value, number_of_bands, name):
    """A scalar is used for all bands; a list must have one value per band."""
    if np.ndim(value) == 0:
        return [value]*number_of_bands
    if len(value) != number_of_bands:
        raise ValueError(f"Give one value of {name} per image ({number_of_bands}), or a single value for all of them.")
    return list(value)


def normalize_band(image, valid, white_percentile, black_level=0.0):
    """
    Background-subtracted band divided by its white point (percentile of the valid pixels), so that all bands have similar levels.
    black_level is in units of the background noise: positive values hide the noise of the sky (darker background), negative values
    lift the sky (greyer background).
    """
    _, background, background_rms = sigma_clipped_stats(image[valid], sigma=3.0, maxiters=5)
    black = background + black_level*background_rms
    white = np.nanpercentile(image[valid] - black, white_percentile)
    if not np.isfinite(white) or white <= 0:
        white = np.nanmax(image[valid] - black)
    return (image - black)/max(white, 1e-12)


def normalize_bands_by_flux(bands, valid, exposure_times, zero_points, white_percentile, black_levels):
    """
    Bands on a common flux scale: each band is background-subtracted and divided by its exposure time (count rate), and, if zero points
    are given (m = zero_point - 2.5 log10(count rate)), converted to flux relative to Vega (an A0 star has the same flux in all bands and
    looks white). All bands share the same white point (a percentile of the brightest band at each pixel), so the colors show the real
    flux ratios between the bands.
    """
    rates, blacks = [], []
    for index, band in enumerate(bands):
        _, background, background_rms = sigma_clipped_stats(band[valid], sigma=3.0, maxiters=5)
        factor = 1.0/exposure_times[index]
        if zero_points is not None:
            factor *= 10**(-0.4*zero_points[index])
        rates.append((band - background)*factor)
        blacks.append(black_levels[index]*background_rms*factor)
    brightest = np.max([rate[valid] for rate in rates], axis=0)
    white = np.nanpercentile(brightest, white_percentile)
    if not np.isfinite(white) or white <= 0:
        white = np.nanmax(brightest)
    return [(rate - black)/max(white, 1e-12) for rate, black in zip(rates, blacks)]


def smooth_band(image, smoothing_sigma):
    """Gaussian smoothing (sigma in pixels) that ignores NaN pixels: reduces the noise of faint diffuse light."""
    if not smoothing_sigma:
        return image
    good = np.isfinite(image)
    weight = np.maximum(ndimage.gaussian_filter(good.astype(float), smoothing_sigma), 1e-6)
    smooth = ndimage.gaussian_filter(np.where(good, image, 0.0), smoothing_sigma)/weight
    return np.where(good, smooth, np.nan)


def mix_colors(normalized_bands, colors):
    """
    Linear RGB image: sum of the normalized bands, each multiplied by its color (r, g, b), with every channel divided by the sum of
    the colors in that channel (so that e.g. three bands in blue, green and red, or any set of colors adding up to white, give
    neutral grey for a source with the same normalized level in all bands).
    """
    rgb_colors = np.array([to_rgb(color) for color in colors])
    shape = normalized_bands[0].shape
    rgb = np.zeros(shape + (3,))
    for band, color in zip(normalized_bands, rgb_colors):
        rgb += band[..., None]*color[None, None, :]
    channel_weight = rgb_colors.sum(axis=0)
    channel_weight[channel_weight == 0] = 1.0
    return rgb/channel_weight[None, None, :]


def stretch_rgb(rgb, stretch="log", strength=None, color_mode="channels"):
    """
    Stretch of a linear RGB image (1 = white point).
    color_mode = "channels": each channel is stretched separately, as in DS9 (rgb frames) and most image viewers; the cores of bright
    stars turn white and the faint parts keep their colors.
    color_mode = "preserve": the intensity I = mean(R, G, B) is stretched and the three channels are multiplied by the same factor f(I)/I
    (Lupton et al. 2004): the color of every pixel is kept, even in the brightest stars (pixels where a channel exceeds 1 are scaled down
    as a whole).
    strength: a for the log stretch log10(1 + a x)/log10(1 + a) (default 1000, as in DS9) and for the asinh stretch
    asinh(a x)/asinh(a) (default 100).
    """
    if stretch not in VALID_STRETCHES:
        raise ValueError(f"Invalid stretch '{stretch}'. Options are: " + ", ".join(f'"{name}"' for name in VALID_STRETCHES) + ".")
    if color_mode not in ("channels", "preserve"):
        raise ValueError("color_mode must be 'channels' or 'preserve'.")
    if strength is None:
        strength = {"log": 1000.0, "asinh": 100.0, "linear": 1.0}[stretch]

    def function(values):
        values = np.clip(values, 0, None)
        if stretch == "asinh":
            return np.arcsinh(strength*values)/np.arcsinh(strength)
        if stretch == "log":
            return np.log10(1 + strength*values)/np.log10(1 + strength)
        return values

    rgb = np.where(np.isfinite(rgb), rgb, 0.0)
    if color_mode == "channels":
        return np.clip(function(np.clip(rgb, 0, 1)), 0, 1)
    intensity = rgb.mean(axis=2)
    stretched = function(intensity)
    factor = np.where(intensity > 0, stretched/np.where(intensity > 0, intensity, 1.0), 0.0)
    result = np.clip(rgb*factor[..., None], 0, None)
    peak = result.max(axis=2)
    result = np.where(peak[..., None] > 1, result/np.maximum(peak, 1e-12)[..., None], result)
    return np.clip(result, 0, 1)


def adjust_rgb(rgb, gamma=1.0, color_saturation=1.0, brightness=1.0, contrast=1.0):
    """
    Final cosmetic adjustments of a stretched RGB image (values 0-1): color saturation (0 = grey scale, 1 = unchanged, > 1 = more
    vivid), gamma (< 1 brightens the faint parts, > 1 darkens them), contrast (around the mid grey 0.5) and brightness (multiplicative).
    """
    grey = rgb.mean(axis=2, keepdims=True)
    rgb = grey + color_saturation*(rgb - grey)
    rgb = np.clip(rgb, 0, 1)**gamma
    rgb = (rgb - 0.5)*contrast + 0.5
    return np.clip(rgb*brightness, 0, 1)


def show(rgb, title, crop_box=None, figure_size=None, show_axes=True, background_color=None):
    """Plot of an RGB image (origin at the bottom left), optionally with the crop box."""
    from matplotlib.patches import Rectangle
    if figure_size is None:
        figure_size = (10, 10*rgb.shape[0]/rgb.shape[1] + 0.6)
    figure, axis = plt.subplots(figsize=figure_size)
    if background_color is not None:
        figure.patch.set_facecolor(background_color)
    axis.imshow(rgb, origin="lower", interpolation="nearest")
    if crop_box is not None:
        x1, x2, y1, y2 = crop_box
        axis.add_patch(Rectangle((x1 - 0.5, y1 - 0.5), x2 - x1, y2 - y1, fill=False, edgecolor="white", linestyle="--", linewidth=1.5,
                                 label="final crop"))
        axis.legend(loc="upper right", fontsize=9, framealpha=0.6)
    if title:
        axis.set_title(title, fontsize=12)
    if show_axes:
        axis.set_xlabel("x (pixels)")
        axis.set_ylabel("y (pixels)")
    else:
        axis.axis("off")
    plt.tight_layout()
    plt.show()


def save(rgb, output_file, file_format=None, header=None, crop_box=None, colors=None, names=None):
    """Save the RGB image as png (8 bits per channel) or fits (cube of 3 planes R, G, B, with the WCS of the reference image)."""
    output_file = Path(output_file)
    file_format = (file_format or output_file.suffix.lstrip(".") or "png").lower()
    if file_format in ("fit", "fts"):
        file_format = "fits"
    if file_format not in ("png", "fits"):
        raise ValueError("The colored image can be saved as 'png' or 'fits'.")
    if output_file.suffix.lower().lstrip(".") != file_format and not (file_format == "fits" and output_file.suffix.lower() in (".fit", ".fts")):
        output_file = output_file.with_suffix("." + file_format)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if file_format == "png":
        plt.imsave(output_file, np.flipud(rgb))                       # images are displayed with the origin at the bottom
    else:
        cube = np.moveaxis(rgb, 2, 0).astype(np.float32)               # (3, rows, columns): planes R, G, B
        new_header = fits.Header()
        if header is not None:
            try:
                from astropy.wcs import WCS
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    wcs = WCS(header).celestial
                if wcs.has_celestial:
                    new_header.update(wcs.to_header())
                    if crop_box is not None:
                        new_header["CRPIX1"] -= crop_box[0]
                        new_header["CRPIX2"] -= crop_box[2]
            except Exception:
                pass
            for keyword in ("OBJECT", "TELESCOP", "INSTRUME", "DATE-OBS"):
                if keyword in header:
                    new_header[keyword] = header[keyword]
        new_header["CTYPE3"] = ("RGB", "planes: red, green, blue")
        for index, (name, color) in enumerate(zip(names or [], colors or []), start=1):
            new_header[f"BAND{index}"] = (Path(name).name[:60], "input image")
            new_header[f"COLOR{index}"] = (str(color)[:60], "color of this image in the composite")
        new_header["COMMENT"] = "Color composite made with easyspec cleaning.generate_colored_image()"
        fits.PrimaryHDU(cube, header=new_header).writeto(output_file, overwrite=True)
    return output_file
