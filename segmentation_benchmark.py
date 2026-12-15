#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created for T-cell 3D segmentation using u-Segment3D.

Standalone pipeline:
    0. Discover and read channel-1/channel-2 TIFFs across all requested datasets
    1. Interpolate Z to isotropic resolution
    2. Manual preprocessing
    3. u-Segment3D preprocessing
    4. Cellpose 2D in XY, XZ, YZ
    5. u-Segment3D direct 2D-to-3D aggregation
    6. Z=166 forbidden-slice constraint
    7. u-Segment3D postprocessing
    8. Z=166 forbidden-slice constraint
    9. Serial label diffusion
   10. Z=166 forbidden-slice constraint
   11. Serial guided filtering
   12. Z=166 forbidden-slice constraint
   13. Save exact final TIFFs and RGB label visualizations
   14. Read final TIFF back and validate

The pipeline does NOT load any previously generated segmentation.
Each run uses only the original intensity TIFF for that dataset/channel/timepoint.

RGB segmentation outputs reproduce the original u-Segment3D
save_segmentation() behavior:
    - skimage.color.label2rgb
    - Seaborn Spectral palette
    - 16 colors
    - background label = 0

Folder naming follows the original u-Segment3D T-cell example:
    Tcells_segment/
        input_image_max-projection.png
        input_image_midslices-projection.png
        preprocessed_image_max-projection.png
        preprocessed_image_midslices-projection.png
        preprocessed_image_input.tif
        cellpose_xy/
        cellpose_xz/
        cellpose_yz/
        uSegment3D_Tcells_labels.tif
        uSegment3D_Tcells_labels-RGB.tif
        uSegment3D_Tcells_3Dcombined_probs_and_gradients.pkl
        uSegment3D_Tcells_labels_postprocess-diffuse.tif
        uSegment3D_Tcells_labels_postprocess-diffuse-RGB.tif
        uSegment3D_Tcells_labels_postprocess-diffuse-guided_filter.tif
        uSegment3D_Tcells_labels_postprocess-diffuse-guided_filter-RGB.tif
        ...
"""

# =============================================================================
# 0. IMPORTS AND CONFIGURATION
# =============================================================================

import os
import gc
import json
import re
import pickle
import warnings
import traceback

# IMPORTANT:
# Use a non-GUI matplotlib backend. This prevents Tkinter-related crashes
# during multiprocessing / cleanup on Windows.
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np
import scipy.ndimage as ndimage

import skimage.io as skio
import skimage.segmentation as sksegmentation
import skimage.measure as skmeasure
import skimage.filters as skfilters
import skimage.morphology as skmorph
import skimage.exposure as skexposure
import skimage.color as skcolor

from scipy.ndimage import zoom

import seaborn as sns

import segment3D.parameters as uSegment3D_params
import segment3D.gpu as uSegment3D_gpu
import segment3D.usegment3d as uSegment3D
import segment3D.filters as uSegment3D_filters
import segment3D.file_io as uSegment3D_fio
import segment3D.segmentation as uSegment3D_segment


# =============================================================================
# USER SETTINGS
# =============================================================================

# -------------------------------------------------------------------------
# INPUT DATASET DISCOVERY
# -------------------------------------------------------------------------
#
# Expected layout:
#
# Data_split/
#   Col1_run1/
#       channel_1/c1_t01.tif ...
#       channel_2/c2_t01.tif ...
#   Col1_run4/
#       channel_1/...
#       channel_2/...
#   Col2_run1/
#       channel_1/...
#       channel_2/...
#   Col2_run3/
#       channel_1/...
#       channel_2/...
#   Col2_run4/
#       channel_1/...
#       channel_2/...
#
# The pipeline automatically finds every TIFF timepoint that exists.
# Missing timepoints are skipped rather than treated as errors.
# -------------------------------------------------------------------------

PROJECT_ROOT = (
    r"D:"
)

DATA_SPLIT_ROOT = os.path.join(
    PROJECT_ROOT,
    "Data_split"
)

DATASET_FOLDERS = [
    "Col1_run1",
]

#    "Col1_run4",
#    "Col2_run1",
#    "Col2_run3",
#    "Col2_run4",

CHANNELS_TO_PROCESS = [
    1,
    2,
]

# Process every timepoint actually present in each channel folder.
# Set this to a list such as [1, 2, 3] if you ever want to restrict the run.
TIMEPOINTS_TO_PROCESS = None

# All benchmark outputs are kept separate from the original input data.
BENCHMARK_OUTPUT_ROOT = os.path.join(
    PROJECT_ROOT,
    "segmentation_benchmark_results_usegment",
    "uSegment3D"
)

# If True, an already-completed timepoint is not recomputed.
SKIP_IF_COMPLETE = True

# -------------------------------------------------------------------------
# FAIL-SAFE SETTINGS
# -------------------------------------------------------------------------

# A volume is considered definitely blank if it has no intensity range
# or contains no nonzero voxels. Low-signal/noisy volumes are NOT silently
# discarded; they are allowed to reach Cellpose/u-Segment3D and are caught
# by the per-timepoint exception handler if the segmentation fails.
BLANK_NONZERO_VOXELS_MIN = 1

# Write a status JSON for every discovered timepoint, including skipped,
# blank, missing, failed, and successful cases.
WRITE_STATUS_FILES = True

# -------------------------------------------------------------------------
# Runtime globals populated for each dataset/timepoint.
# The original pipeline below uses these names throughout its code.
# -------------------------------------------------------------------------

TIMEPOINT = None
CHANNEL_NUMBER = None
DATASET_NAME = None
INPUT_TIF = None
SAVECELLFOLDER = None

XY_VOXEL_SIZE_UM = 0.1853
Z_VOXEL_SIZE_UM = 1.0

# Interpolate Z to the XY resolution.
ZOOM_FACTOR_Z = Z_VOXEL_SIZE_UM / XY_VOXEL_SIZE_UM

# This should produce:
#
#       31 x 512 x 512
#
# -> approximately
#
#       167 x 512 x 512
#
EXPECTED_INTERPOLATED_Z = None

# -------------------------------------------------------------------------
# Manual preprocessing
# -------------------------------------------------------------------------

MEDIAN_FILTER_SIZE = 3

GAUSSIAN_SIGMA_XY = 1.5
GAUSSIAN_SIGMA_Z = 0.27795

# -------------------------------------------------------------------------
# Cellpose
# -------------------------------------------------------------------------

CELLPOSE_MODEL = "cyto"
CELLPOSE_GPU = True

# Use the validated fixed diameter rather than automatically changing the
# diameter independently for every view.
CELLPOSE_FIXED_DIAMETER = 50.0

# -------------------------------------------------------------------------
# u-Segment3D aggregation
# -------------------------------------------------------------------------

GRADIENT_DECAY = 0.25

# Leave probability threshold as None so u-Segment3D performs its normal
# automatic thresholding.
AGGREGATION_PROB_THRESHOLD = None

# -------------------------------------------------------------------------
# Critical biological/acquisition constraint
#
# The interpolated volume has Z indices:
#
#       0 ... 166
#
# Z=166 is forbidden from containing foreground.
# -------------------------------------------------------------------------

FORBIDDEN_Z_MAX_SLICES = 1

# -------------------------------------------------------------------------
# RGB label visualization
#
# These settings reproduce the original u-Segment3D save_segmentation()
# implementation:
#
#     skcolor.label2rgb(
#         labels,
#         colors=sns.color_palette(
#             "Spectral",
#             n_colors=16
#         ),
#         bg_label=0
#     )
# -------------------------------------------------------------------------

RGB_CMAP_NAME = "Spectral"
RGB_N_COLORS = 16


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def make_folder(path):
    """Create a folder if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def print_volume_statistics(name, volume):
    """Print useful statistics for an image or segmentation."""
    volume = np.asarray(volume)

    print()
    print("======================================================")
    print(name)
    print("Shape:", volume.shape)
    print("Dtype:", volume.dtype)

    if volume.size > 0:
        print("Min:", np.min(volume))
        print("Max:", np.max(volume))

        if volume.ndim == 3:
            foreground = np.count_nonzero(volume)
            print("Nonzero voxels:", foreground)

            if np.issubdtype(volume.dtype, np.integer):
                labels = np.unique(volume)
                print("Number of labels:", max(len(labels) - 1, 0))

    print("======================================================")


def constrain_forbidden_z_slices(segmentation, n_forbidden=1):
    """
    Remove all foreground from the final Z slice(s).

    For a volume with shape (Z, Y, X), the forbidden slices are:
        Z = shape[0]-1
        Z = shape[0]-2
        ...
    """

    out = np.asarray(segmentation).copy()

    if n_forbidden <= 0:
        return out

    if out.ndim != 3:
        raise ValueError(
            f"Expected a 3D segmentation, got shape {out.shape}"
        )

    n_forbidden = min(n_forbidden, out.shape[0])

    out[-n_forbidden:] = 0

    return out


def count_foreground_in_forbidden_z(segmentation, n_forbidden=1):
    """Count foreground voxels in forbidden Z slices."""
    segmentation = np.asarray(segmentation)

    if n_forbidden <= 0:
        return 0

    n_forbidden = min(n_forbidden, segmentation.shape[0])

    return int(np.count_nonzero(segmentation[-n_forbidden:]))


def validate_no_foreground_in_forbidden_z(segmentation, stage_name):
    """
    Hard validation that forbidden Z slices contain no foreground.
    """

    count = count_foreground_in_forbidden_z(
        segmentation,
        FORBIDDEN_Z_MAX_SLICES
    )

    print(
        f"[Z CONSTRAINT] {stage_name}: "
        f"foreground in forbidden Z slices = {count}"
    )

    if count != 0:
        raise RuntimeError(
            f"CRITICAL ERROR: {stage_name} contains {count} foreground "
            f"voxels in the forbidden final Z slice(s)."
        )


def save_exact_tiff(path, array):
    """
    Save an exact TIFF filename using skimage.io.imsave.

    We intentionally do NOT use uSegment3D_fio.save_segmentation here
    because that function creates additional suffixes around the requested
    filename.
    """

    array = np.asarray(array)

    if array.dtype == bool:
        output = array.astype(np.uint8)

    elif np.issubdtype(array.dtype, np.integer):
        max_value = int(np.max(array)) if array.size else 0

        if max_value <= np.iinfo(np.uint16).max:
            output = array.astype(np.uint16)
        else:
            output = array.astype(np.uint32)

    elif np.issubdtype(array.dtype, np.floating):
        output = array.astype(np.float32)

    else:
        output = array

    skio.imsave(
        path,
        output,
        check_contrast=False
    )

    if not os.path.isfile(path):
        raise RuntimeError(
            f"TIFF save failed. Expected file does not exist:\n{path}"
        )

    print("Saved exact TIFF:")
    print(f"  {path}")


def save_binary_tiff(path, segmentation):
    """Save a binary 0/1 segmentation TIFF."""
    binary = (np.asarray(segmentation) > 0).astype(np.uint8)

    skio.imsave(
        path,
        binary,
        check_contrast=False
    )

    if not os.path.isfile(path):
        raise RuntimeError(
            f"Binary TIFF save failed:\n{path}"
        )

    print("Saved binary TIFF:")
    print(f"  {path}")


def save_rgb_label_tiff(path, segmentation):
    """
    Save an RGB visualization of a labeled segmentation.

    This intentionally reproduces the RGB portion of the original
    u-Segment3D save_segmentation() function:

        labels_color = np.uint8(
            255 * skcolor.label2rgb(
                labels,
                colors=sns.color_palette(
                    "Spectral",
                    n_colors=16
                ),
                bg_label=0
            )
        )

    Each integer label therefore receives a visualization color while
    label 0 remains the background.

    IMPORTANT:
    This RGB TIFF is a visualization only. The original integer-label TIFF
    remains the authoritative segmentation for quantitative analysis.
    """

    labels = np.asarray(segmentation)

    if labels.ndim != 3:
        raise ValueError(
            f"RGB label TIFF requires a 3D label volume. "
            f"Got shape {labels.shape}"
        )

    if not np.issubdtype(labels.dtype, np.integer):
        labels = labels.astype(np.uint32)

    print()
    print("Creating RGB label visualization...")
    print("  Output:", path)
    print("  Colormap:", RGB_CMAP_NAME)
    print("  Number of colors:", RGB_N_COLORS)

    # Match the original u-Segment3D implementation.
    colors = sns.color_palette(
        RGB_CMAP_NAME,
        n_colors=RGB_N_COLORS
    )

    labels_color = skcolor.label2rgb(
        labels,
        colors=colors,
        bg_label=0
    )

    labels_color = np.uint8(
        np.clip(
            255.0 * labels_color,
            0,
            255
        )
    )

    # Verify RGB dimensions.
    expected_shape = (
        labels.shape[0],
        labels.shape[1],
        labels.shape[2],
        3
    )

    if labels_color.shape != expected_shape:
        raise RuntimeError(
            "RGB label volume has unexpected shape.\n"
            f"Expected: {expected_shape}\n"
            f"Actual:   {labels_color.shape}"
        )

    skio.imsave(
        path,
        labels_color,
        check_contrast=False
    )

    if not os.path.isfile(path):
        raise RuntimeError(
            f"RGB TIFF save failed:\n{path}"
        )

    print("Saved RGB label TIFF:")
    print(f"  {path}")


def save_numpy_array(path, array):
    """Save a NumPy array."""
    np.save(path, np.asarray(array))

    if not os.path.isfile(path):
        raise RuntimeError(
            f"NumPy save failed:\n{path}"
        )

    print("Saved NumPy array:")
    print(f"  {path}")


def save_pickle(path, dictionary):
    """Save a Python dictionary using pickle."""
    with open(path, "wb") as f:
        pickle.dump(
            dictionary,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    if not os.path.isfile(path):
        raise RuntimeError(
            f"Pickle save failed:\n{path}"
        )

    print("Saved pickle:")
    print(f"  {path}")


def save_json(path, dictionary):
    """Save configuration / metadata as JSON."""

    def convert(obj):

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, np.generic):
            return obj.item()

        if isinstance(obj, dict):
            return {
                str(k): convert(v)
                for k, v in obj.items()
            }

        if isinstance(obj, (list, tuple)):
            return [
                convert(v)
                for v in obj
            ]

        return obj

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            convert(dictionary),
            f,
            indent=2
        )

    if not os.path.isfile(path):
        raise RuntimeError(
            f"JSON save failed:\n{path}"
        )

    print("Saved JSON:")
    print(f"  {path}")


# =============================================================================

# =============================================================================
# MULTI-DATASET INPUT DISCOVERY + FAIL-SAFE HELPERS
# =============================================================================

def discover_input_files():
    """
    Discover all requested channel/timepoint TIFFs.

    The folder names are explicit so that only the five requested datasets
    and channels 1 and 2 are processed. Timepoints are discovered from the
    files actually present in each channel folder.
    """

    pattern = re.compile(
        r"^c(?P<channel>\d+)_t(?P<timepoint>\d+)\.(?:tif|tiff)$",
        re.IGNORECASE
    )

    discovered = []
    missing_channel_folders = []

    for dataset_name in DATASET_FOLDERS:

        for channel in CHANNELS_TO_PROCESS:

            channel_folder = os.path.join(
                DATA_SPLIT_ROOT,
                dataset_name,
                f"channel_{channel}"
            )

            if not os.path.isdir(channel_folder):
                missing_channel_folders.append(
                    channel_folder
                )
                continue

            for filename in sorted(
                os.listdir(channel_folder)
            ):

                match = pattern.match(filename)

                if match is None:
                    continue

                file_channel = int(
                    match.group("channel")
                )

                timepoint = int(
                    match.group("timepoint")
                )

                if file_channel != channel:
                    continue

                if (
                    TIMEPOINTS_TO_PROCESS is not None
                    and timepoint not in TIMEPOINTS_TO_PROCESS
                ):
                    continue

                input_tif = os.path.join(
                    channel_folder,
                    filename
                )

                discovered.append(
                    {
                        "dataset": dataset_name,
                        "channel": channel,
                        "timepoint": timepoint,
                        "input_tif": os.path.abspath(input_tif),
                    }
                )

    discovered.sort(
        key=lambda x: (
            x["dataset"],
            x["channel"],
            x["timepoint"]
        )
    )

    return discovered, missing_channel_folders


def get_output_folder(dataset_name, channel, timepoint):
    """
    Create a unique output folder for each dataset/channel/timepoint.

    Example:
        segmentation_benchmark_results/
            uSegment3D/
                Col1_run1/
                    channel_1/
                        t01/
                            Tcells_segment/
    """

    return os.path.join(
        BENCHMARK_OUTPUT_ROOT,
        dataset_name,
        f"channel_{channel}",
        f"t{timepoint:02d}",
        "Tcells_segment"
    )


def inspect_input_volume(input_tif):
    """
    Read and classify an input volume before running segmentation.

    Returns:
        (status, message, volume)

    status is one of:
        VALID
        BLANK
        INVALID

    We deliberately use conservative blank detection:
      - zero-size volume -> INVALID
      - non-3D -> INVALID
      - non-finite values -> INVALID
      - no nonzero voxels -> BLANK
      - zero intensity range -> BLANK

    A merely low-intensity image is NOT automatically classified as blank.
    """

    try:
        volume = skio.imread(
            input_tif
        )

    except Exception as exc:

        return (
            "INVALID",
            f"Could not read TIFF: {repr(exc)}",
            None
        )

    volume = np.asarray(volume)

    if volume.size == 0:

        return (
            "INVALID",
            "TIFF contains zero voxels.",
            volume
        )

    if volume.ndim != 3:

        return (
            "INVALID",
            f"Expected a 3D TIFF; got shape {volume.shape}.",
            volume
        )

    if not np.all(
        np.isfinite(
            volume.astype(np.float64, copy=False)
        )
    ):

        return (
            "INVALID",
            "TIFF contains NaN or infinite values.",
            volume
        )

    nonzero_count = int(
        np.count_nonzero(volume)
    )

    if nonzero_count < BLANK_NONZERO_VOXELS_MIN:

        return (
            "BLANK",
            (
                "No meaningful nonzero voxels were detected "
                f"(nonzero voxels = {nonzero_count})."
            ),
            volume
        )

    volume_min = np.min(volume)
    volume_max = np.max(volume)

    if volume_min == volume_max:

        return (
            "BLANK",
            (
                "Volume has no intensity variation "
                f"(min=max={volume_min})."
            ),
            volume
        )

    return (
        "VALID",
        (
            f"Valid 3D volume: shape={volume.shape}, "
            f"dtype={volume.dtype}, "
            f"min={volume_min}, max={volume_max}, "
            f"nonzero={nonzero_count}"
        ),
        volume
    )


def write_status_json(
    savefolder,
    status,
    dataset_name,
    channel,
    timepoint,
    input_tif,
    message,
    exception_text=None
):
    """Write a machine-readable status file for one dataset/timepoint."""

    if not WRITE_STATUS_FILES:
        return

    os.makedirs(
        savefolder,
        exist_ok=True
    )

    status_data = {
        "dataset": dataset_name,
        "channel": channel,
        "timepoint": timepoint,
        "input_tif": input_tif,
        "status": status,
        "message": message,
    }

    if exception_text is not None:
        status_data[
            "exception"
        ] = exception_text

    status_path = os.path.join(
        savefolder,
        "run_status.json"
    )

    with open(
        status_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            status_data,
            f,
            indent=2
        )


def clear_gpu_memory_if_possible():
    """
    Best-effort GPU cleanup after a failed timepoint.

    This does not change the environment or CUDA configuration.
    """

    try:

        import torch

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    except Exception:
        pass

    try:

        import cupy

        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()

    except Exception:
        pass

    gc.collect()


# SERIAL LABEL DIFFUSION
#
# This is the same algorithm used internally by:
#
#     uSegment3D.label_diffuse_3D_cell_segmentation_MP
#
# except that the multiprocessing Pool has been removed.
#
# This avoids the Windows/Tkinter multiprocessing cleanup problem encountered
# during your previous runs.
# =============================================================================

def label_diffuse_3D_cell_segmentation_serial(
    segmentation,
    guide_image,
    params
):
    """
    Serial replacement for:
        uSegment3D.label_diffuse_3D_cell_segmentation_MP

    The internal u-Segment3D algorithm is preserved:
      - normalize guide image
      - pad volume
      - identify individual objects
      - extract each object bounding box
      - pad each bounding box
      - run diffuse_labels3D
      - place the refined object back into the volume
      - unpad

    Only the multiprocessing Pool is removed.
    """

    print()
    print("======================================================")
    print("SERIAL LABEL DIFFUSION")
    print("======================================================")

    guide_img = uSegment3D_filters.normalize(
        guide_image,
        pmin=params["guide_img"]["pmin"],
        pmax=params["guide_img"]["pmax"],
        clip=True
    )

    refine_clamp = params["diffusion"]["refine_clamp"]
    refine_iters = params["diffusion"]["refine_iters"]
    refine_alpha = params["diffusion"]["refine_alpha"]
    noprogress_bool = params["diffusion"]["noprogress_bool"]
    affinity_type = params["diffusion"]["affinity_type"]

    pad_size = params["diffusion"]["pad_size"]

    pad = np.hstack([
        pad_size,
        pad_size,
        pad_size
    ])

    padding = (
        (pad_size, pad_size),
        (pad_size, pad_size),
        (pad_size, pad_size)
    )

    guide_img_pad = np.pad(
        guide_img,
        padding,
        mode="reflect"
    )

    segmentation_pad = np.pad(
        segmentation,
        padding,
        mode="constant"
    ).astype(
        np.asarray(segmentation).dtype
    )

    cells = skmeasure.regionprops(
        segmentation_pad
    )

    cells_id = np.setdiff1d(
        np.unique(segmentation_pad),
        0
    )

    bboxes = [
        cells[ii].bbox
        for ii in range(len(cells))
    ]

    print(
        "Number of objects:",
        len(cells)
    )

    print(
        "Diffusion iterations:",
        refine_iters
    )

    print(
        "Diffusion alpha:",
        refine_alpha
    )

    print(
        "Diffusion clamp:",
        refine_clamp
    )

    print(
        "Padding:",
        pad_size
    )

    results = []

    for obj_id in range(len(cells)):

        if (
            obj_id % 10 == 0
            or obj_id == len(cells) - 1
        ):

            print(
                f"  Diffusing object "
                f"{obj_id + 1}/{len(cells)}"
            )

        bbox = bboxes[obj_id]

        label_bbox = segmentation_pad[
            bbox[0] - pad[0]:bbox[3] + pad[0],
            bbox[1] - pad[1]:bbox[4] + pad[1],
            bbox[2] - pad[2]:bbox[5] + pad[2]
        ]

        label_img = guide_img_pad[
            bbox[0] - pad[0]:bbox[3] + pad[0],
            bbox[1] - pad[1]:bbox[4] + pad[1],
            bbox[2] - pad[2]:bbox[5] + pad[2]
        ]

        label_bbox_refine = (
            uSegment3D_filters.diffuse_labels3D(
                (label_bbox == cells_id[obj_id]) * 1,
                label_img,
                clamp=refine_clamp,
                n_iter=refine_iters,
                alpha=refine_alpha,
                noprogress=noprogress_bool,
                affinity_type=affinity_type
            )
        )

        label_coords = np.argwhere(
            label_bbox_refine > 0
        )

        if len(label_coords) > 0:

            label_coords = (
                label_coords
                + (
                    bbox[:3] - pad[:3]
                )[None, :]
            )

        else:

            label_coords = []

        results.append(
            label_coords
        )

    segmentation_pad_clean = np.zeros_like(
        segmentation_pad
    )

    for res_ii in range(len(results)):

        res_cell = results[res_ii]

        if len(res_cell) > 0:

            segmentation_pad_clean[
                res_cell[:, 0],
                res_cell[:, 1],
                res_cell[:, 2]
            ] = cells_id[res_ii]

    segmentation_diffuse = (
        segmentation_pad_clean[
            padding[0][0]:
            padding[0][0] + segmentation.shape[0],

            padding[1][0]:
            padding[1][0] + segmentation.shape[1],

            padding[2][0]:
            padding[2][0] + segmentation.shape[2]
        ]
    )

    print_volume_statistics(
        "LABEL DIFFUSION OUTPUT",
        segmentation_diffuse
    )

    return segmentation_diffuse


# =============================================================================
# SERIAL GUIDED FILTER
#
# This is the same algorithm used internally by:
#
#     uSegment3D.guided_filter_3D_cell_segmentation_MP
#
# except that the multiprocessing Pool is removed.
# =============================================================================

def guided_filter_3D_cell_segmentation_serial(
    segmentation,
    guide_image,
    params
):
    """
    Serial replacement for:
        uSegment3D.guided_filter_3D_cell_segmentation_MP

    The u-Segment3D guided filtering algorithm is preserved.
    Only multiprocessing is removed.
    """

    print()
    print("======================================================")
    print("SERIAL GUIDED FILTER")
    print("======================================================")

    guide_img = uSegment3D_filters.normalize(
        guide_image,
        pmin=params["guide_img"]["pmin"],
        pmax=params["guide_img"]["pmax"],
        clip=True
    )

    # -------------------------------------------------------------------------
    # Ridge enhancement
    # -------------------------------------------------------------------------

    if params["ridge_filter"]["do_ridge_enhance"]:

        if params["ridge_filter"]["do_multiprocess_2D"]:

            guide_img_edge = skfilters.meijering(
                guide_img,
                sigmas=params["ridge_filter"]["sigmas"],
                black_ridges=params["ridge_filter"]["black_ridges"]
            )

        else:

            guide_img_edge = skfilters.meijering(
                guide_img,
                sigmas=params["ridge_filter"]["sigmas"],
                black_ridges=params["ridge_filter"]["black_ridges"]
            )

        guide_img = (
            (1.0 - params["ridge_filter"]["mix_ratio"])
            * guide_img
            +
            params["ridge_filter"]["mix_ratio"]
            * uSegment3D_filters.normalize(
                guide_img_edge,
                pmin=params["ridge_filter"]["pmin"],
                pmax=params["ridge_filter"]["pmax"],
                clip=True
            )
        )

    # -------------------------------------------------------------------------
    # Parameters
    # -------------------------------------------------------------------------

    pad_size = params["guide_filter"]["pad_size"]

    size_factor = params["guide_filter"]["size_factor"]

    use_adaptive_radius = (
        params["guide_filter"]["adaptive_radius_bool"]
    )

    min_protrusion_size = (
        params["guide_filter"]["min_protrusion_size"]
    )

    mode = params["guide_filter"]["mode"]

    base_dilate = (
        params["guide_filter"]["base_dilate"]
    )

    base_erode = (
        params["guide_filter"]["base_erode"]
    )

    guide_filter_eps = (
        params["guide_filter"]["eps"]
    )

    guide_radius = (
        params["guide_filter"]["radius"]
    )

    threshold_level = (
        params["guide_filter"]["threshold_level"]
    )

    n_thresholds = (
        params["guide_filter"]["threshold_nlevels"]
    )

    use_int = (
        params["guide_filter"]["use_int"]
    )

    collision_erode = (
        params["guide_filter"]["collision_erode"]
    )

    collision_close = (
        params["guide_filter"]["collision_close"]
    )

    collision_dilate = (
        params["guide_filter"]["collision_dilate"]
    )

    collision_fill_holes = (
        params["guide_filter"]["collision_fill_holes"]
    )

    # -------------------------------------------------------------------------
    # Padding
    # -------------------------------------------------------------------------

    pad = np.hstack([
        pad_size,
        pad_size,
        pad_size
    ])

    padding = (
        (pad_size, pad_size),
        (pad_size, pad_size),
        (pad_size, pad_size)
    )

    guide_img_pad = np.pad(
        guide_img,
        padding,
        mode="reflect"
    )

    segmentation_pad = np.pad(
        segmentation,
        padding,
        mode="constant"
    ).astype(
        np.asarray(segmentation).dtype
    )

    # -------------------------------------------------------------------------
    # Find objects
    # -------------------------------------------------------------------------

    cells = skmeasure.regionprops(
        segmentation_pad
    )

    cells_id = np.setdiff1d(
        np.unique(segmentation_pad),
        0
    )

    bboxes = [
        cells[ii].bbox
        for ii in range(len(cells))
    ]

    print(
        "Number of objects:",
        len(cells)
    )

    print(
        "Adaptive radius:",
        use_adaptive_radius
    )

    print(
        "Size factor:",
        size_factor
    )

    print(
        "Minimum protrusion size:",
        min_protrusion_size
    )

    print(
        "Mode:",
        mode
    )

    print(
        "Guide filter epsilon:",
        guide_filter_eps
    )

    results = []

    # -------------------------------------------------------------------------
    # Process every object serially
    # -------------------------------------------------------------------------

    for obj_id in range(len(cells)):

        if (
            obj_id % 10 == 0
            or obj_id == len(cells) - 1
        ):

            print(
                f"  Guided filtering object "
                f"{obj_id + 1}/{len(cells)}"
            )

        bbox = bboxes[obj_id]

        label_bbox = segmentation_pad[
            bbox[0] - pad[0]:bbox[3] + pad[0],
            bbox[1] - pad[1]:bbox[4] + pad[1],
            bbox[2] - pad[2]:bbox[5] + pad[2]
        ]

        label_img = guide_img_pad[
            bbox[0] - pad[0]:bbox[3] + pad[0],
            bbox[1] - pad[1]:bbox[4] + pad[1],
            bbox[2] - pad[2]:bbox[5] + pad[2]
        ]

        # Same mean-size calculation as u-Segment3D.
        mean_size = np.prod(
            label_bbox.shape
        ) ** (1.0 / 3.0)

        label_binary = (
            label_bbox == cells_id[obj_id]
        )

        if use_int:
            label_binary = (
                label_binary * 1
            )

        else:
            label_binary = (
                label_binary * 1.0
            )

        # ---------------------------------------------------------------------
        # Guided filter
        # ---------------------------------------------------------------------

        if use_adaptive_radius:

            radius = np.maximum(
                min_protrusion_size,
                mean_size * size_factor
            )

        else:

            radius = guide_radius

        label_bbox_refine_guided = (
            uSegment3D_filters.guidedfilter(
                label_binary,
                label_img,
                radius=radius,
                eps=guide_filter_eps
            )
        )

        # ---------------------------------------------------------------------
        # Threshold guided-filter response
        # ---------------------------------------------------------------------

        threshold_values = (
            skfilters.threshold_multiotsu(
                label_bbox_refine_guided,
                n_thresholds
            )
        )

        threshold = (
            threshold_values[
                threshold_level
            ]
        )

        label_bbox_refine = (
            label_bbox_refine_guided >= threshold
        )

        # ---------------------------------------------------------------------
        # Keep largest component
        # ---------------------------------------------------------------------

        label_bbox_refine = (
            uSegment3D_filters.largest_component_vol(
                label_bbox_refine
            )
        )

        # ---------------------------------------------------------------------
        # Additive mode
        # ---------------------------------------------------------------------

        if mode == "additive":

            base = (
                label_bbox == cells_id[obj_id]
            ).copy()

            if base_dilate > 0:

                base = skmorph.binary_dilation(
                    base,
                    skmorph.ball(
                        base_dilate
                    )
                )

            elif base_erode > 0:

                base = skmorph.binary_erosion(
                    base,
                    skmorph.ball(
                        base_erode
                    )
                )

            label_bbox_refine = (
                np.logical_or(
                    label_bbox_refine,
                    base
                )
            )

        # ---------------------------------------------------------------------
        # Collision protection
        # ---------------------------------------------------------------------

        if collision_erode > 0:

            allowed_region = (
                skmorph.binary_erosion(
                    label_bbox == 0,
                    skmorph.ball(
                        collision_erode
                    )
                )
            )

            label_bbox_refine = (
                np.logical_or(
                    label_bbox == cells_id[obj_id],
                    allowed_region
                )
                * label_bbox_refine
            )

        # ---------------------------------------------------------------------
        # Morphological cleanup
        # ---------------------------------------------------------------------

        if collision_close > 0:

            label_bbox_refine = (
                skmorph.binary_closing(
                    label_bbox_refine,
                    skmorph.ball(
                        collision_close
                    )
                )
            )

        if collision_dilate > 0:

            label_bbox_refine = (
                skmorph.binary_dilation(
                    label_bbox_refine,
                    skmorph.ball(
                        collision_dilate
                    )
                )
            )

        if collision_fill_holes:

            label_bbox_refine = (
                ndimage.binary_fill_holes(
                    label_bbox_refine
                )
            )

        # Final largest component.
        label_bbox_refine = (
            uSegment3D_filters.largest_component_vol(
                label_bbox_refine
            )
        )

        # ---------------------------------------------------------------------
        # Convert to global coordinates
        # ---------------------------------------------------------------------

        label_coords = np.argwhere(
            label_bbox_refine > 0
        )

        if len(label_coords) > 0:

            label_coords = (
                label_coords
                + (
                    bbox[:3] - pad[:3]
                )[None, :]
            )

        results.append(
            label_coords
        )

    # -------------------------------------------------------------------------
    # Reconstruct segmentation
    # -------------------------------------------------------------------------

    segmentation_pad_clean = np.zeros_like(
        segmentation_pad
    )

    for res_ii in range(len(results)):

        res_cell = results[res_ii]

        if len(res_cell) > 0:

            segmentation_pad_clean[
                res_cell[:, 0],
                res_cell[:, 1],
                res_cell[:, 2]
            ] = cells_id[res_ii]

    # -------------------------------------------------------------------------
    # Unpad
    # -------------------------------------------------------------------------

    segmentation_guided = (
        segmentation_pad_clean[
            padding[0][0]:
            padding[0][0] + segmentation.shape[0],

            padding[1][0]:
            padding[1][0] + segmentation.shape[1],

            padding[2][0]:
            padding[2][0] + segmentation.shape[2]
        ]
    )

    print_volume_statistics(
        "GUIDED FILTER OUTPUT",
        segmentation_guided
    )

    return segmentation_guided, guide_img


# =============================================================================
# SAVE OVERLAY FIGURE
# =============================================================================

def save_segmentation_overlay(
    image,
    segmentation,
    path,
    title
):
    """
    Save three orthogonal maximum/mid-slice overlays.
    """

    zmid = image.shape[0] // 2
    ymid = image.shape[1] // 2
    xmid = image.shape[2] // 2

    fig = plt.figure(
        figsize=(10, 10)
    )

    plt.subplot(131)

    plt.title(title)

    plt.imshow(
        sksegmentation.mark_boundaries(
            np.dstack([
                image[zmid],
                image[zmid],
                image[zmid]
            ]),
            segmentation[zmid],
            color=(0, 1, 0),
            mode="thick"
        )
    )

    plt.subplot(132)

    plt.imshow(
        sksegmentation.mark_boundaries(
            np.dstack([
                image[:, ymid],
                image[:, ymid],
                image[:, ymid]
            ]),
            segmentation[:, ymid],
            color=(0, 1, 0),
            mode="thick"
        )
    )

    plt.subplot(133)

    plt.imshow(
        sksegmentation.mark_boundaries(
            np.dstack([
                image[:, :, xmid],
                image[:, :, xmid],
                image[:, :, xmid]
            ]),
            segmentation[:, :, xmid],
            color=(0, 1, 0),
            mode="thick"
        )
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved overlay:")
    print(f"  {path}")


# =============================================================================
# MAIN
# =============================================================================

def run_one_dataset(
    input_tif,
    savefolder,
    timepoint,
    dataset_name,
    channel,
):
    """Run the original full u-Segment3D pipeline for one input TIFF."""

    global TIMEPOINT
    global CHANNEL_NUMBER
    global DATASET_NAME
    global INPUT_TIF
    global SAVECELLFOLDER

    TIMEPOINT = timepoint
    CHANNEL_NUMBER = channel
    DATASET_NAME = dataset_name
    INPUT_TIF = input_tif
    SAVECELLFOLDER = savefolder


    print()
    print("######################################################")
    print("#                                                    #")
    print("#        u-Segment3D T-CELL PIPELINE                #")
    print("#                                                    #")
    print("######################################################")
    print()

    # =========================================================================
    # CREATE OUTPUT FOLDER
    # =========================================================================

    make_folder(
        SAVECELLFOLDER
    )

    print("Input TIFF:")
    print(INPUT_TIF)

    print()
    print("Output folder:")
    print(SAVECELLFOLDER)

    if not os.path.isfile(INPUT_TIF):

        raise FileNotFoundError(
            f"Input TIFF does not exist:\n{INPUT_TIF}"
        )

    # =========================================================================
    # 0. READ THE IMAGE DATA
    # =========================================================================

    print()
    print("======================================================")
    print("0. READ THE IMAGE DATA")
    print("======================================================")

    img_original = skio.imread(
        INPUT_TIF
    )

    print_volume_statistics(
        "ORIGINAL INPUT TO U-SEGMENT3D",
        img_original
    )

    if img_original.ndim != 3:

        raise ValueError(
            f"Expected a 3D TIFF. Got shape {img_original.shape}"
        )

    # =========================================================================
    # 1. INTERPOLATE Z TO ISOTROPIC RESOLUTION
    # =========================================================================

    print()
    print("======================================================")
    print("1. INTERPOLATE Z TO ISOTROPIC RESOLUTION")
    print("======================================================")

    print(
        f"Original voxel size: "
        f"Z={Z_VOXEL_SIZE_UM} um, "
        f"XY={XY_VOXEL_SIZE_UM} um"
    )

    print(
        f"Z interpolation factor: "
        f"{ZOOM_FACTOR_Z:.9f}"
    )

    # During the segmentation benchmark, use the configured spline order
    # (order=3 = cubic spline).  The legacy standalone pipeline remains
    # unchanged at order=1 when it is not being called by the benchmark.
    interpolation_order_this_run = (
        int(INTERPOLATION_ORDER)
        if CURRENT_BENCHMARK_CONFIG is not None
        else 1
    )

    print(
        f"Interpolation method: scipy.ndimage.zoom, spline order="
        f"{interpolation_order_this_run}"
    )

    img = zoom(
        img_original.astype(np.float32),
        (
            ZOOM_FACTOR_Z,
            1,
            1
        ),
        order=interpolation_order_this_run
    )

    # The benchmark explicitly records the image before and after Z
    # interpolation so the interpolation-related noise/texture change can
    # be inspected in XY, XZ, and YZ views.
    if CURRENT_BENCHMARK_CONFIG is not None:
        save_exact_tiff(
            os.path.join(
                SAVECELLFOLDER,
                "00_original_input_benchmark.tif"
            ),
            img_original
        )
        save_volume_views(
            img_original,
            SAVECELLFOLDER,
            "00_original_input_benchmark"
        )
        save_exact_tiff(
            os.path.join(
                SAVECELLFOLDER,
                "01_spline_interpolated_input.tif"
            ),
            img
        )
        save_volume_views(
            img,
            SAVECELLFOLDER,
            "01_spline_interpolated_input"
        )
        save_interpolation_noise_comparison(
            img_original,
            img,
            SAVECELLFOLDER,
            "01_spline_interpolation_noise"
        )

    print_volume_statistics(
        "ISOTROPICALLY INTERPOLATED IMAGE",
        img
    )

    print(
        f"Expected interpolated Z: "
        f"{EXPECTED_INTERPOLATED_Z}"
    )

    print(
        f"Actual interpolated Z: "
        f"{img.shape[0]}"
    )

    # =========================================================================
    # SAVE INPUT MAX PROJECTIONS
    # =========================================================================

    print()
    print("Saving input projections...")

    fig = plt.figure(
        figsize=(10, 10)
    )

    plt.subplot(131)

    plt.title(
        "Max. Projection Z"
    )

    plt.imshow(
        img.max(axis=0),
        cmap="gray"
    )

    plt.subplot(132)

    plt.title(
        "Max. Projection Y"
    )

    plt.imshow(
        img.max(axis=1),
        cmap="gray"
    )

    plt.subplot(133)

    plt.title(
        "Max. Projection X"
    )

    plt.imshow(
        img.max(axis=2),
        cmap="gray"
    )

    plt.savefig(
        os.path.join(
            SAVECELLFOLDER,
            "input_image_max-projection.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    fig = plt.figure(
        figsize=(10, 10)
    )

    zmid = img.shape[0] // 2
    ymid = img.shape[1] // 2
    xmid = img.shape[2] // 2

    plt.subplot(131)

    plt.title(
        "Mid Slice Z"
    )

    plt.imshow(
        img[zmid],
        cmap="gray"
    )

    plt.subplot(132)

    plt.title(
        "Mid Slice Y"
    )

    plt.imshow(
        img[:, ymid],
        cmap="gray"
    )

    plt.subplot(133)

    plt.title(
        "Mid Slice X"
    )

    plt.imshow(
        img[:, :, xmid],
        cmap="gray"
    )

    plt.savefig(
        os.path.join(
            SAVECELLFOLDER,
            "input_image_midslices-projection.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # =========================================================================
    # 2. MANUAL PREPROCESSING
    # =========================================================================

    print()
    print("======================================================")
    print("2. MANUAL PREPROCESSING")
    print("======================================================")

    print(
        f"Median filter size: "
        f"{MEDIAN_FILTER_SIZE}"
    )

    print(
        f"Gaussian sigma XY: "
        f"{GAUSSIAN_SIGMA_XY}"
    )

    print(
        f"Gaussian sigma Z: "
        f"{GAUSSIAN_SIGMA_Z}"
    )

    # -------------------------------------------------------------------------
    # Median filtering
    # -------------------------------------------------------------------------

    img = ndimage.median_filter(
        img,
        size=MEDIAN_FILTER_SIZE
    )

    # -------------------------------------------------------------------------
    # Gaussian filtering
    #
    # Axis order:
    #       Z, Y, X
    #
    # Therefore:
    #       sigma = (sigma_Z, sigma_XY, sigma_XY)
    # -------------------------------------------------------------------------

    img = ndimage.gaussian_filter(
        img,
        sigma=(
            GAUSSIAN_SIGMA_Z,
            GAUSSIAN_SIGMA_XY,
            GAUSSIAN_SIGMA_XY
        )
    )

    # =========================================================================
    # 3. u-SEGMENT3D PREPROCESSING
    # =========================================================================

    print()
    print("======================================================")
    print("3. u-SEGMENT3D PREPROCESSING")
    print("======================================================")

    preprocess_params = (
        uSegment3D_params.get_preprocess_params()
    )

    print(
        "========== preprocessing parameters ========"
    )

    print(
        preprocess_params
    )

    print(
        "============================================"
    )

    # The image has already been interpolated to isotropic voxel spacing.
    preprocess_params["voxel_res"] = [
        1,
        1,
        1
    ]

    preprocess_params["factor"] = 1.0

    # This matches the validated pipeline.
    preprocess_params["do_bg_correction"] = False

    print()
    print(
        "Updated preprocessing parameters:"
    )

    print(
        preprocess_params
    )

    img_preprocess = (
        uSegment3D.preprocess_imgs(
            img,
            params=preprocess_params
        )
    )

    img_preprocess = np.squeeze(
        img_preprocess
    ).astype(np.float32)

    print_volume_statistics(
        "u-SEGMENT3D PREPROCESSED IMAGE",
        img_preprocess
    )

    # =========================================================================
    # SAVE PREPROCESSED PROJECTIONS
    # =========================================================================

    fig = plt.figure(
        figsize=(10, 10)
    )

    plt.subplot(131)

    plt.title(
        "Max. Projection of preprocessed"
    )

    plt.imshow(
        img_preprocess.max(axis=0),
        cmap="gray"
    )

    plt.subplot(132)

    plt.imshow(
        img_preprocess.max(axis=1),
        cmap="gray"
    )

    plt.subplot(133)

    plt.imshow(
        img_preprocess.max(axis=2),
        cmap="gray"
    )

    plt.savefig(
        os.path.join(
            SAVECELLFOLDER,
            "preprocessed_image_max-projection.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    fig = plt.figure(
        figsize=(10, 10)
    )

    plt.subplot(131)

    plt.title(
        "Mid Slices of preprocessed"
    )

    plt.imshow(
        img_preprocess[
            img_preprocess.shape[0] // 2
        ],
        cmap="gray"
    )

    plt.subplot(132)

    plt.imshow(
        img_preprocess[
            :,
            img_preprocess.shape[1] // 2
        ],
        cmap="gray"
    )

    plt.subplot(133)

    plt.imshow(
        img_preprocess[
            :,
            :,
            img_preprocess.shape[2] // 2
        ],
        cmap="gray"
    )

    plt.savefig(
        os.path.join(
            SAVECELLFOLDER,
            "preprocessed_image_midslices-projection.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    skio.imsave(
        os.path.join(
            SAVECELLFOLDER,
            "preprocessed_image_input.tif"
        ),
        np.uint8(
            np.clip(
                255.0 * img_preprocess,
                0,
                255
            )
        ),
        check_contrast=False
    )

    # =========================================================================
    # 4. CELLPOSE 2D IN XY / XZ / YZ
    # =========================================================================

    print()
    print("======================================================")
    print("4. CELLPOSE 2D")
    print("======================================================")

    cellpose_segment_params = (
        uSegment3D_params.get_Cellpose_autotune_params()
    )

    print(
        "========== Cellpose segmentation parameters ========"
    )

    print(
        cellpose_segment_params
    )

    print(
        "============================================"
    )

    cellpose_segment_params[
        "cellpose_modelname"
    ] = CELLPOSE_MODEL

    cellpose_segment_params[
        "gpu"
    ] = CELLPOSE_GPU

    cellpose_segment_params[
        "model_invert"
    ] = False

    cellpose_segment_params[
        "use_Cellpose_auto_diameter"
    ] = False

    cellpose_segment_params[
        "best_diam"
    ] = CELLPOSE_FIXED_DIAMETER

    cellpose_segment_params[
        "hist_norm"
    ] = False

    cellpose_segment_params[
        "debug_viz"
    ] = False

    cellpose_segment_params[
        "show_img_bounds"
    ] = False

    if len(img_preprocess.shape) == 3:

        img_preprocess_cellpose = (
            img_preprocess[..., None]
        )

    else:

        img_preprocess_cellpose = (
            img_preprocess
        )

    # -------------------------------------------------------------------------
    # XY
    # -------------------------------------------------------------------------

    savefolderplots_xy = os.path.join(
        SAVECELLFOLDER,
        "cellpose_xy"
    )

    uSegment3D_fio.mkdir(
        savefolderplots_xy
    )

    cellpose_segment_params[
        "saveplotsfolder"
    ] = savefolderplots_xy

    print()
    print("Running Cellpose XY...")

    (
        img_segment_2D_xy_diams,
        img_segment_3D_xy_probs,
        img_segment_2D_xy_flows,
        img_segment_2D_xy_styles
    ) = uSegment3D.Cellpose2D_model_auto(
        img_preprocess_cellpose,
        view="xy",
        params=cellpose_segment_params,
        basename=None,
        savefolder=None
    )

    print(
        "XY Cellpose diameter information:",
        img_segment_2D_xy_diams
    )

    # -------------------------------------------------------------------------
    # XZ
    # -------------------------------------------------------------------------

    savefolderplots_xz = os.path.join(
        SAVECELLFOLDER,
        "cellpose_xz"
    )

    uSegment3D_fio.mkdir(
        savefolderplots_xz
    )

    cellpose_segment_params[
        "saveplotsfolder"
    ] = savefolderplots_xz

    print()
    print("Running Cellpose XZ...")

    (
        img_segment_2D_xz_diams,
        img_segment_3D_xz_probs,
        img_segment_2D_xz_flows,
        img_segment_2D_xz_styles
    ) = uSegment3D.Cellpose2D_model_auto(
        img_preprocess_cellpose,
        view="xz",
        params=cellpose_segment_params,
        basename=None,
        savefolder=None
    )

    print(
        "XZ Cellpose diameter information:",
        img_segment_2D_xz_diams
    )

    # -------------------------------------------------------------------------
    # YZ
    # -------------------------------------------------------------------------

    savefolderplots_yz = os.path.join(
        SAVECELLFOLDER,
        "cellpose_yz"
    )

    uSegment3D_fio.mkdir(
        savefolderplots_yz
    )

    cellpose_segment_params[
        "saveplotsfolder"
    ] = savefolderplots_yz

    print()
    print("Running Cellpose YZ...")

    (
        img_segment_2D_yz_diams,
        img_segment_3D_yz_probs,
        img_segment_2D_yz_flows,
        img_segment_2D_yz_styles
    ) = uSegment3D.Cellpose2D_model_auto(
        img_preprocess_cellpose,
        view="yz",
        params=cellpose_segment_params,
        basename=None,
        savefolder=None
    )

    print(
        "YZ Cellpose diameter information:",
        img_segment_2D_yz_diams
    )

    # -------------------------------------------------------------------------
    # Save Cellpose probability maps and flows.
    # -------------------------------------------------------------------------

    save_numpy_array(
        os.path.join(
            SAVECELLFOLDER,
            "cellpose_xy_probability.npy"
        ),
        img_segment_3D_xy_probs
    )

    save_numpy_array(
        os.path.join(
            SAVECELLFOLDER,
            "cellpose_xy_flows.npy"
        ),
        img_segment_2D_xy_flows
    )

    save_numpy_array(
        os.path.join(
            SAVECELLFOLDER,
            "cellpose_xz_probability.npy"
        ),
        img_segment_3D_xz_probs
    )

    save_numpy_array(
        os.path.join(
            SAVECELLFOLDER,
            "cellpose_xz_flows.npy"
        ),
        img_segment_2D_xz_flows
    )

    save_numpy_array(
        os.path.join(
            SAVECELLFOLDER,
            "cellpose_yz_probability.npy"
        ),
        img_segment_3D_yz_probs
    )

    save_numpy_array(
        os.path.join(
            SAVECELLFOLDER,
            "cellpose_yz_flows.npy"
        ),
        img_segment_2D_yz_flows
    )

    gc.collect()

    # =========================================================================
    # 5. u-SEGMENT3D 2D -> 3D AGGREGATION
    # =========================================================================

    print()
    print("======================================================")
    print("5. u-SEGMENT3D 2D -> 3D AGGREGATION")
    print("======================================================")

    aggregation_params = (
        uSegment3D_params.get_2D_to_3D_aggregation_params()
    )

    print(
        "========== Default 2D-to-3D aggregation parameters ========"
    )

    print(
        aggregation_params
    )

    print(
        "============================================"
    )

    aggregation_params[
        "combine_cell_probs"
    ][
        "cellpose_prob_mask"
    ] = True

    aggregation_params[
        "combine_cell_probs"
    ][
        "threshold_n_levels"
    ] = 3

    aggregation_params[
        "combine_cell_probs"
    ][
        "prob_thresh"
    ] = AGGREGATION_PROB_THRESHOLD

    aggregation_params[
        "gradient_descent"
    ][
        "gradient_decay"
    ] = GRADIENT_DECAY

    aggregation_params[
        "gradient_descent"
    ][
        "do_mp"
    ] = False

    segmentation3D, (
        probability3D,
        gradients3D
    ) = (
        uSegment3D.aggregate_2D_to_3D_segmentation_direct_method(
            probs=[
                img_segment_3D_xy_probs,
                img_segment_3D_xz_probs,
                img_segment_3D_yz_probs
            ],

            gradients=[
                img_segment_2D_xy_flows,
                img_segment_2D_xz_flows,
                img_segment_2D_yz_flows
            ],

            params=aggregation_params,

            savefolder=None,
            basename=None
        )
    )

    print_volume_statistics(
        "RAW u-Segment3D AGGREGATION",
        segmentation3D
    )

    # =========================================================================
    # CRITICAL Z CONSTRAINT #1
    # =========================================================================

    print()
    print(
        "Applying forbidden Z-slice constraint after aggregation..."
    )

    segmentation3D = (
        constrain_forbidden_z_slices(
            segmentation3D,
            FORBIDDEN_Z_MAX_SLICES
        )
    )

    validate_no_foreground_in_forbidden_z(
        segmentation3D,
        "aggregation"
    )

    print_volume_statistics(
        "u-Segment3D AGGREGATION AFTER Z CONSTRAINT",
        segmentation3D
    )

    # -------------------------------------------------------------------------
    # Save combined probability + gradients
    # -------------------------------------------------------------------------

    save_pickle(
        os.path.join(
            SAVECELLFOLDER,
            "uSegment3D_Tcells_3Dcombined_probs_and_gradients"
        ),
        {
            "probs": probability3D.astype(
                np.float32
            ),

            "gradients": gradients3D.astype(
                np.float32
            )
        }
    )

    # -------------------------------------------------------------------------
    # Save aggregation segmentation.
    # -------------------------------------------------------------------------

    AGGREGATION_TIFF = os.path.join(
        SAVECELLFOLDER,
        "uSegment3D_Tcells_labels.tif"
    )

    AGGREGATION_RGB_TIFF = os.path.join(
        SAVECELLFOLDER,
        "uSegment3D_Tcells_labels-RGB.tif"
    )

    AGGREGATION_BINARY_TIFF = os.path.join(
        SAVECELLFOLDER,
        "uSegment3D_Tcells_labels_binary.tif"
    )

    save_exact_tiff(
        AGGREGATION_TIFF,
        segmentation3D
    )

    save_rgb_label_tiff(
        AGGREGATION_RGB_TIFF,
        segmentation3D
    )

    save_binary_tiff(
        AGGREGATION_BINARY_TIFF,
        segmentation3D
    )

    # =========================================================================
    # 6. STANDARD u-SEGMENT3D POSTPROCESSING
    # =========================================================================

    print()
    print("======================================================")
    print("6. u-SEGMENT3D POSTPROCESSING")
    print("======================================================")

    postprocess_segment_params = (
        uSegment3D_params.get_postprocess_segmentation_params()
    )

    postprocess_segment_params[
        "flow_consistency"
    ][
        "n_cpu"
    ] = 1

    print(
        "========== Default size and flow-consistency filtering parameters ========"
    )

    print(
        postprocess_segment_params
    )

    print(
        "============================================"
    )

    segmentation3D_filt, flow_consistency_intermediates = (
        uSegment3D.postprocess_3D_cell_segmentation(
            segmentation3D,

            aggregation_params=aggregation_params,

            postprocess_params=postprocess_segment_params,

            cell_gradients=gradients3D,

            savefolder=None,

            basename=None
        )
    )

    print_volume_statistics(
        "u-Segment3D POSTPROCESSING OUTPUT",
        segmentation3D_filt
    )

    # =========================================================================
    # CRITICAL Z CONSTRAINT #2
    # =========================================================================

    segmentation3D_filt = (
        constrain_forbidden_z_slices(
            segmentation3D_filt,
            FORBIDDEN_Z_MAX_SLICES
        )
    )

    validate_no_foreground_in_forbidden_z(
        segmentation3D_filt,
        "standard postprocessing"
    )

    # =========================================================================
    # SAVE POSTPROCESSING OVERLAY
    # =========================================================================

    save_segmentation_overlay(
        img_preprocess,
        segmentation3D_filt,
        os.path.join(
            SAVECELLFOLDER,
            "segmentation_filt_overlay_image_midslices-projection.png"
        ),
        "Mid Slices Segmentation Overlay"
    )

    # =========================================================================
    # 7. LABEL DIFFUSION
    # =========================================================================

    print()
    print("======================================================")
    print("7. LABEL DIFFUSION")
    print("======================================================")

    label_diffusion_params = (
        uSegment3D_params.get_label_diffusion_params()
    )

    label_diffusion_params[
        "diffusion"
    ][
        "refine_iters"
    ] = 25

    label_diffusion_params[
        "diffusion"
    ][
        "refine_alpha"
    ] = 0.5

    label_diffusion_params[
        "diffusion"
    ][
        "refine_clamp"
    ] = 0.75

    label_diffusion_params[
        "diffusion"
    ][
        "n_cpu"
    ] = 1

    # -------------------------------------------------------------------------
    # Construct guide image.
    # -------------------------------------------------------------------------

    guide_image = (
        img_preprocess[..., 0].copy()
        if img_preprocess.ndim == 4
        else img_preprocess.copy()
    )

    guide_image = ndimage.gaussian_filter(
        guide_image,
        sigma=1
    )

    guide_image = skexposure.adjust_gamma(
        guide_image,
        gamma=0.4
    )

    guide_image = uSegment3D_filters.normalize(
        guide_image,
        clip=True
    )

    # -------------------------------------------------------------------------
    # Remove cells without enough intensity.
    # -------------------------------------------------------------------------

    guide_img_intensity = (
        img_preprocess[..., 0].copy()
        if img_preprocess.ndim == 4
        else img_preprocess.copy()
    )

    guide_img_intensity = (
        uSegment3D_filters.normalize(
            guide_img_intensity,
            clip=True
        )
    )

    cells_id = np.setdiff1d(
        np.unique(segmentation3D_filt),
        0
    )

    remove_ids = []

    global_mean_intensity = np.mean(
        guide_img_intensity
    )

    for rr in cells_id:

        mean_I = np.mean(
            guide_img_intensity[
                segmentation3D_filt == rr
            ]
        )

        if mean_I < global_mean_intensity:

            remove_ids.append(rr)

    print(
        "Cells before intensity filtering:",
        len(cells_id)
    )

    print(
        "Cells removed by intensity filtering:",
        len(remove_ids)
    )

    for rr in remove_ids:

        segmentation3D_filt[
            segmentation3D_filt == rr
        ] = 0

    segmentation3D_filt = (
        constrain_forbidden_z_slices(
            segmentation3D_filt,
            FORBIDDEN_Z_MAX_SLICES
        )
    )

    validate_no_foreground_in_forbidden_z(
        segmentation3D_filt,
        "pre-label-diffusion"
    )

    # -------------------------------------------------------------------------
    # SERIAL LABEL DIFFUSION
    # -------------------------------------------------------------------------

    segmentation3D_filt_diffuse = (
        label_diffuse_3D_cell_segmentation_serial(
            segmentation3D_filt,
            guide_image=guide_image,
            params=label_diffusion_params
        )
    )

    # =========================================================================
    # CRITICAL Z CONSTRAINT #3
    # =========================================================================

    segmentation3D_filt_diffuse = (
        constrain_forbidden_z_slices(
            segmentation3D_filt_diffuse,
            FORBIDDEN_Z_MAX_SLICES
        )
    )

    validate_no_foreground_in_forbidden_z(
        segmentation3D_filt_diffuse,
        "label diffusion"
    )

    print_volume_statistics(
        "POST-LABEL-DIFFUSION SEGMENTATION",
        segmentation3D_filt_diffuse
    )

    # =========================================================================
    # SAVE LABEL-DIFFUSION OVERLAY
    # =========================================================================

    save_segmentation_overlay(
        img_preprocess,
        segmentation3D_filt_diffuse,
        os.path.join(
            SAVECELLFOLDER,
            "segmentation_label-diffuse_overlay_image_midslices-projection.png"
        ),
        "Mid Slices Segmentation Overlay (Post label diffusion)"
    )

    # =========================================================================
    # SAVE LABEL-DIFFUSION SEGMENTATION
    # =========================================================================

    DIFFUSE_TIFF = os.path.join(
        SAVECELLFOLDER,
        "uSegment3D_Tcells_labels_postprocess-diffuse.tif"
    )

    DIFFUSE_RGB_TIFF = os.path.join(
        SAVECELLFOLDER,
        "uSegment3D_Tcells_labels_postprocess-diffuse-RGB.tif"
    )

    DIFFUSE_BINARY_TIFF = os.path.join(
        SAVECELLFOLDER,
        "uSegment3D_Tcells_labels_postprocess-diffuse_binary.tif"
    )

    save_exact_tiff(
        DIFFUSE_TIFF,
        segmentation3D_filt_diffuse
    )

    save_rgb_label_tiff(
        DIFFUSE_RGB_TIFF,
        segmentation3D_filt_diffuse
    )

    save_binary_tiff(
        DIFFUSE_BINARY_TIFF,
        segmentation3D_filt_diffuse
    )

    # =========================================================================
    # 8. GUIDED FILTER
    # =========================================================================

    print()
    print("======================================================")
    print("8. GUIDED FILTER")
    print("======================================================")

    guided_filter_params = (
        uSegment3D_params.get_guided_filter_params()
    )

    # -------------------------------------------------------------------------
    # Ridge enhancement
    # -------------------------------------------------------------------------

    guided_filter_params[
        "ridge_filter"
    ][
        "do_ridge_enhance"
    ] = False

    guided_filter_params[
        "ridge_filter"
    ][
        "mix_ratio"
    ] = 0.5

    guided_filter_params[
        "ridge_filter"
    ][
        "sigmas"
    ] = [2.0]

    # -------------------------------------------------------------------------
    # Adaptive guided filter
    # -------------------------------------------------------------------------

    guided_filter_params[
        "guide_filter"
    ][
        "min_protrusion_size"
    ] = 15

    guided_filter_params[
        "guide_filter"
    ][
        "adaptive_radius_bool"
    ] = True

    guided_filter_params[
        "guide_filter"
    ][
        "size_factor"
    ] = 0.5

    guided_filter_params[
        "guide_filter"
    ][
        "eps"
    ] = 1e-4

    # -------------------------------------------------------------------------
    # Additive mode
    # -------------------------------------------------------------------------

    guided_filter_params[
        "guide_filter"
    ][
        "mode"
    ] = "additive"

    guided_filter_params[
        "guide_filter"
    ][
        "base_dilate"
    ] = 1

    guided_filter_params[
        "guide_filter"
    ][
        "base_erode"
    ] = 0

    # -------------------------------------------------------------------------
    # Collision handling
    # -------------------------------------------------------------------------

    guided_filter_params[
        "guide_filter"
    ][
        "collision_erode"
    ] = 2

    guided_filter_params[
        "guide_filter"
    ][
        "collision_close"
    ] = 3

    guided_filter_params[
        "guide_filter"
    ][
        "collision_dilate"
    ] = 0

    guided_filter_params[
        "guide_filter"
    ][
        "collision_fill_holes"
    ] = True

    # -------------------------------------------------------------------------
    # Use intensity / edge behavior
    # -------------------------------------------------------------------------

    guided_filter_params[
        "guide_filter"
    ][
        "use_int"
    ] = 1

    guided_filter_params[
        "guide_filter"
    ][
        "n_cpu"
    ] = 1

    # =========================================================================
    # CONSTRUCT GUIDED-FILTER IMAGE
    # =========================================================================

    guide_image = (
        img_preprocess[..., 0].copy()
        if img_preprocess.ndim == 4
        else img_preprocess.copy()
    )

    guide_image = (
        skexposure.equalize_adapthist(
            guide_image,
            clip_limit=0.05
        )
    )

    guide_image = (
        uSegment3D_filters.normalize(
            guide_image,
            clip=True
        )
    )

    # =========================================================================
    # SERIAL GUIDED FILTER
    # =========================================================================

    (
        segmentation3D_filt_guide,
        guide_image_used
    ) = (
        guided_filter_3D_cell_segmentation_serial(
            segmentation3D_filt_diffuse,
            guide_image=guide_image,
            params=guided_filter_params
        )
    )

    # =========================================================================
    # CRITICAL Z CONSTRAINT #4
    # =========================================================================

    segmentation3D_filt_guide = (
        constrain_forbidden_z_slices(
            segmentation3D_filt_guide,
            FORBIDDEN_Z_MAX_SLICES
        )
    )

    validate_no_foreground_in_forbidden_z(
        segmentation3D_filt_guide,
        "guided filter"
    )

    print_volume_statistics(
        "FINAL GUIDED-FILTER SEGMENTATION",
        segmentation3D_filt_guide
    )

    # =========================================================================
    # SAVE GUIDED-FILTER OVERLAY
    # =========================================================================

    save_segmentation_overlay(
        guide_image_used,
        segmentation3D_filt_guide,
        os.path.join(
            SAVECELLFOLDER,
            "segmentation_guide-filter_overlay_image_midslices-projection.png"
        ),
        "Mid Slices Segmentation Overlay (Post guided filter)"
    )

    # =========================================================================
    # 9. SAVE FINAL SEGMENTATION
    # =========================================================================

    print()
    print("======================================================")
    print("9. SAVE FINAL SEGMENTATION")
    print("======================================================")

    FINAL_TIFF = os.path.join(
        SAVECELLFOLDER,
        "uSegment3D_Tcells_labels_postprocess-diffuse-guided_filter.tif"
    )

    FINAL_RGB_TIFF = os.path.join(
        SAVECELLFOLDER,
        "uSegment3D_Tcells_labels_postprocess-diffuse-guided_filter-RGB.tif"
    )

    FINAL_BINARY_TIFF = os.path.join(
        SAVECELLFOLDER,
        "uSegment3D_Tcells_labels_postprocess-diffuse-guided_filter_binary.tif"
    )

    # IMPORTANT:
    # Direct skimage save is used so that the exact requested filename exists.
    save_exact_tiff(
        FINAL_TIFF,
        segmentation3D_filt_guide
    )

    # RGB visualization matching the original u-Segment3D output.
    save_rgb_label_tiff(
        FINAL_RGB_TIFF,
        segmentation3D_filt_guide
    )

    save_binary_tiff(
        FINAL_BINARY_TIFF,
        segmentation3D_filt_guide
    )

    # =========================================================================
    # 10. FINAL VALIDATION
    # =========================================================================

    print()
    print("======================================================")
    print("10. FINAL VALIDATION")
    print("======================================================")

    if not os.path.isfile(FINAL_TIFF):

        raise RuntimeError(
            "FINAL TIFF DOES NOT EXIST:\n"
            + FINAL_TIFF
        )

    if not os.path.isfile(FINAL_RGB_TIFF):

        raise RuntimeError(
            "FINAL RGB TIFF DOES NOT EXIST:\n"
            + FINAL_RGB_TIFF
        )

    # -------------------------------------------------------------------------
    # Read exact label file back from disk.
    # -------------------------------------------------------------------------

    final_segmentation_from_disk = (
        skio.imread(
            FINAL_TIFF
        )
    )

    print_volume_statistics(
        "FINAL SEGMENTATION READ BACK FROM DISK",
        final_segmentation_from_disk
    )

    # -------------------------------------------------------------------------
    # Read RGB file back from disk.
    # -------------------------------------------------------------------------

    final_rgb_from_disk = (
        skio.imread(
            FINAL_RGB_TIFF
        )
    )

    print()
    print(
        "FINAL RGB SEGMENTATION READ BACK FROM DISK"
    )

    print(
        "Shape:",
        final_rgb_from_disk.shape
    )

    print(
        "Dtype:",
        final_rgb_from_disk.dtype
    )

    if final_rgb_from_disk.shape != (
        img.shape[0],
        img.shape[1],
        img.shape[2],
        3
    ):

        raise RuntimeError(
            "FINAL RGB TIFF SHAPE MISMATCH\n"
            f"Expected: "
            f"{(img.shape[0], img.shape[1], img.shape[2], 3)}\n"
            f"Actual: "
            f"{final_rgb_from_disk.shape}"
        )

    print(
        "RGB shape validation: PASSED"
    )

    # -------------------------------------------------------------------------
    # Validate label volume shape.
    # -------------------------------------------------------------------------

    if final_segmentation_from_disk.shape != img.shape:

        raise RuntimeError(
            "FINAL SHAPE MISMATCH\n"
            f"Expected: {img.shape}\n"
            f"Actual:   {final_segmentation_from_disk.shape}"
        )

    print(
        "Shape validation: PASSED"
    )

    # -------------------------------------------------------------------------
    # Validate forbidden Z slice.
    # -------------------------------------------------------------------------

    validate_no_foreground_in_forbidden_z(
        final_segmentation_from_disk,
        "FINAL TIFF READ FROM DISK"
    )

    # -------------------------------------------------------------------------
    # Validate that segmentation contains foreground.
    # -------------------------------------------------------------------------

    final_foreground = np.count_nonzero(
        final_segmentation_from_disk
    )

    if final_foreground == 0:

        raise RuntimeError(
            "FINAL SEGMENTATION CONTAINS NO FOREGROUND."
        )

    print(
        "Foreground validation: PASSED"
    )

    # -------------------------------------------------------------------------
    # Final bounding box.
    # -------------------------------------------------------------------------

    coords = np.argwhere(
        final_segmentation_from_disk > 0
    )

    bbox_min = coords.min(
        axis=0
    )

    bbox_max = coords.max(
        axis=0
    )

    print()
    print(
        "FINAL FOREGROUND BOUNDING BOX"
    )

    print(
        "Minimum [Z,Y,X]:",
        bbox_min
    )

    print(
        "Maximum [Z,Y,X]:",
        bbox_max
    )

    print(
        "Final foreground voxels:",
        final_foreground
    )

    # =========================================================================
    # 11. SAVE FINAL METADATA
    # =========================================================================

    metadata = {

            "dataset": DATASET_NAME,

            "channel": CHANNEL_NUMBER,

        "timepoint": TIMEPOINT,

        "input_tif": INPUT_TIF,

        "output_folder": SAVECELLFOLDER,

        "original_shape": list(
            img_original.shape
        ),

        "interpolated_shape": list(
            img.shape
        ),

        "original_dtype": str(
            img_original.dtype
        ),

        "xy_voxel_size_um": XY_VOXEL_SIZE_UM,

        "z_voxel_size_um": Z_VOXEL_SIZE_UM,

        "z_interpolation_factor": ZOOM_FACTOR_Z,

        "median_filter_size": MEDIAN_FILTER_SIZE,

        "gaussian_sigma_xy": GAUSSIAN_SIGMA_XY,

        "gaussian_sigma_z": GAUSSIAN_SIGMA_Z,

        "cellpose_model": CELLPOSE_MODEL,

        "cellpose_gpu": CELLPOSE_GPU,

        "cellpose_fixed_diameter": CELLPOSE_FIXED_DIAMETER,

        "gradient_decay": GRADIENT_DECAY,

        "aggregation_probability_threshold": (
            AGGREGATION_PROB_THRESHOLD
        ),

        "forbidden_z_max_slices": (
            FORBIDDEN_Z_MAX_SLICES
        ),

        "rgb_colormap": RGB_CMAP_NAME,

        "rgb_n_colors": RGB_N_COLORS,

        "final_foreground_voxels": (
            int(final_foreground)
        ),

        "final_bbox_min_zyx": (
            bbox_min.tolist()
        ),

        "final_bbox_max_zyx": (
            bbox_max.tolist()
        ),

        "final_tiff": FINAL_TIFF,

        "final_rgb_tiff": FINAL_RGB_TIFF,

        "final_binary_tiff": FINAL_BINARY_TIFF,

        "aggregation_tiff": AGGREGATION_TIFF,

        "aggregation_rgb_tiff": AGGREGATION_RGB_TIFF,

        "aggregation_binary_tiff": AGGREGATION_BINARY_TIFF,

        "diffuse_tiff": DIFFUSE_TIFF,

        "diffuse_rgb_tiff": DIFFUSE_RGB_TIFF,

        "diffuse_binary_tiff": DIFFUSE_BINARY_TIFF
    }

    save_json(
        os.path.join(
            SAVECELLFOLDER,
            "uSegment3D_Tcells_pipeline_metadata.json"
        ),
        metadata
    )

    # =========================================================================
    # CLEANUP
    # =========================================================================

    del img_segment_3D_xy_probs
    del img_segment_3D_xz_probs
    del img_segment_3D_yz_probs

    del img_segment_2D_xy_flows
    del img_segment_2D_xz_flows
    del img_segment_2D_yz_flows

    del probability3D
    del gradients3D

    gc.collect()

    # =========================================================================
    # FINAL SUCCESS MESSAGE
    # =========================================================================

    print()
    print("######################################################")
    print("#                                                    #")
    print("#              PIPELINE COMPLETE                    #")
    print("#                                                    #")
    print("######################################################")
    print()

    print(
        "Final segmentation:"
    )

    print(
        FINAL_TIFF
    )

    print()

    print(
        "Final RGB segmentation:"
    )

    print(
        FINAL_RGB_TIFF
    )

    print()

    print(
        "Final binary segmentation:"
    )

    print(
        FINAL_BINARY_TIFF
    )

    print()

    print(
        "Aggregation RGB segmentation:"
    )

    print(
        AGGREGATION_RGB_TIFF
    )

    print()

    print(
        "Label-diffusion RGB segmentation:"
    )

    print(
        DIFFUSE_RGB_TIFF
    )

    print()

    print(
        "Final shape:",
        final_segmentation_from_disk.shape
    )

    print(
        "Final foreground voxels:",
        final_foreground
    )

    print(
        "Final bounding box [Z,Y,X]:",
        bbox_min,
        "to",
        bbox_max
    )

    print()

    print(
        "Foreground in forbidden final Z slice:",
        count_foreground_in_forbidden_z(
            final_segmentation_from_disk,
            FORBIDDEN_Z_MAX_SLICES
        )
    )

    print()

    print(
        "RGB label validation: PASSED"
    )

    print()

    print(
        "ALL FINAL VALIDATIONS PASSED."
    )

    print()

    print(
        "Output folder:"
    )

    print(
        SAVECELLFOLDER
    )

# =============================================================================
# MULTI-DATASET DRIVER
# =============================================================================


# =============================================================================
# BENCHMARK EXTENSION
# =============================================================================
# This section replaces the old single-pipeline driver with a true benchmark.
# The original u-Segment3D processing functions above are preserved.
#
# IMPORTANT:
#   - U01-U14 are u-Segment3D direct-method benchmarks.
#   - CP01-CP12 are direct Cellpose 3D benchmarks using Cellpose 3.1.1.2.
#   - Every method gets its own folder.
#   - A blank/bad timepoint is skipped for that method only.
#   - One failed method never stops another method or another timepoint.
#   - Every preprocessing stage and final segmentation is saved.
#
# Runtime note:
#   Running ALL methods on ALL 5 datasets x 2 channels x all timepoints is a
#   large benchmark. The script is intentionally resumable.
# =============================================================================

import copy
import csv
import time


# =============================================================================
# BENCHMARK USER SETTINGS
# =============================================================================

# Use the same Data_split root defined above.
BENCHMARK_ROOT = os.path.join(
    PROJECT_ROOT,
    "segmentation_benchmark_results"
)

USEGMENT_ROOT = os.path.join(
    BENCHMARK_ROOT,
    "uSegment3D"
)

CELLPOSE3D_ROOT = os.path.join(
    BENCHMARK_ROOT,
    "Cellpose3D"
)

# -----------------------------------------------------------------------------
# WHAT TO RUN
# -----------------------------------------------------------------------------

RUN_USEGMENT3D = True
RUN_CELLPOSE3D = True

# True = run every method listed below.
RUN_ALL_METHODS = True

# If RUN_ALL_METHODS=False, list the exact IDs you want here.
SELECTED_USEGMENT_METHODS = [
    "U01_baseline",
]

SELECTED_CELLPOSE_METHODS = [
    "CP01_baseline",
]

# Set to None to process every discovered timepoint.
TIMEPOINTS_TO_PROCESS = None

# Resume behavior. A method is considered complete when its method_status.json
# says SUCCESS and its final segmentation exists.
SKIP_COMPLETED_METHODS = True

# Do not allow one method to consume an unlimited number of GPU allocations.
CLEAR_GPU_BETWEEN_METHODS = True

# Save a CSV summary at the end.
WRITE_CSV_SUMMARY = True

# -----------------------------------------------------------------------------
# IMPORTANT FAIR-COMPARISON SETTINGS
# -----------------------------------------------------------------------------

# All methods begin from the ORIGINAL input and perform their own interpolation.
# This prevents one method from accidentally using another method's output.
INTERPOLATE_TO_ISOTROPIC = True

# Original voxel spacing from your dataset.
BENCHMARK_XY_UM = 0.1853
BENCHMARK_Z_UM = 1.0

# Cubic B-spline interpolation is used for intensity data.
# scipy.ndimage.zoom order=3 performs cubic spline interpolation.
# This is applied only along Z; XY is unchanged.
INTERPOLATION_ORDER = 3

# Forbidden-slice rule from the existing u-Segment3D pipeline.
APPLY_FORBIDDEN_Z_CONSTRAINT = True
FORBIDDEN_Z_SLICES = 1

# -----------------------------------------------------------------------------
# CELLPOSE 3D MODEL
# -----------------------------------------------------------------------------

# This benchmark is intentionally pinned to the Cellpose 3 API because
# u-Segment3D 0.1.7 uses the legacy Cellpose interface.
# Cellpose 3.1.1.2 supports direct 3D evaluation through models.Cellpose.
CELLPOSE3D_GPU = True
CELLPOSE3D_MODEL_TYPE = "cyto3"

# -----------------------------------------------------------------------------
# INPUT FILE DISCOVERY
# -----------------------------------------------------------------------------

BENCHMARK_DATASETS = [
    "Col1_run1",
#    "Col1_run4",
#    "Col2_run1",
#    "Col2_run3",
#    "Col2_run4",
]

BENCHMARK_CHANNELS = [1, 2]


# =============================================================================
# METHOD DEFINITIONS
# =============================================================================
#
# These are deliberately explicit rather than generating a combinatorial grid.
# This makes it possible to identify exactly which biological/processing
# variable produced a result.
#
# U-Segment3D variables tested:
#   * median filtering
#   * weak/normal/strong Gaussian smoothing
#   * median + Gaussian combinations
#   * percentile pre-normalization
#   * u-Segment3D background correction
#   * aggregation probability threshold
#   * gradient decay
#   * aggregation threshold levels
#   * label diffusion refinement iterations
#   * guided-filter epsilon
#   * guided-filter protrusion-size threshold
#
# Cellpose 3D variables tested:
#   * raw vs filtered input
#   * median filtering
#   * weak/normal/strong Gaussian smoothing
#   * Cellpose normalization
#   * diameter
#   * flow threshold
#   * cell probability threshold
#   * resampling
#   * augmentation
#   * 3D flow smoothing
#   * tile overlap
#
# =============================================================================

USEGMENT_METHODS = [
    {
        "id": "U01_baseline",
        "description": "Original validated preprocessing: median 3 + Gaussian XY 1.5",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U02_raw_no_filter",
        "description": "Interpolated intensity only; no manual median/Gaussian filter",
        "median": 1,
        "gaussian_xy": 0.0,
        "gaussian_z": 0.0,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U03_median_only",
        "description": "Median 3 only",
        "median": 3,
        "gaussian_xy": 0.0,
        "gaussian_z": 0.0,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U04_gaussian_weak",
        "description": "Weak Gaussian smoothing",
        "median": 1,
        "gaussian_xy": 0.75,
        "gaussian_z": 0.138975,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U05_gaussian_strong",
        "description": "Strong Gaussian smoothing",
        "median": 1,
        "gaussian_xy": 3.0,
        "gaussian_z": 0.55485,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U06_median5_gaussian",
        "description": "Median 5 + normal Gaussian",
        "median": 5,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U07_median3_gaussian2p5",
        "description": "Median 3 + stronger intermediate Gaussian",
        "median": 3,
        "gaussian_xy": 2.5,
        "gaussian_z": 0.46225,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U08_prepercentile_normalize",
        "description": "Median 3 + Gaussian + percentile normalization before u-Segment3D",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "pre_normalize": True,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U09_bg_correction",
        "description": "Median 3 + Gaussian + u-Segment3D background correction",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "pre_normalize": False,
        "bg_correction": True,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U10_prob_threshold_0p30",
        "description": "Baseline preprocessing + explicit aggregation probability threshold 0.30",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": 0.30,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U11_gradient_decay_0",
        "description": "Baseline preprocessing + gradient decay 0.0",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.0,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U12_gradient_decay_0p50",
        "description": "Baseline preprocessing + gradient decay 0.50",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.50,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U13_label_diffusion_10",
        "description": "Baseline preprocessing + 10 label-diffusion refinement iterations",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 10,
        "guided_eps": 1e-4,
        "guided_min_protrusion": 15,
    },
    {
        "id": "U14_guided_filter_strict",
        "description": "Baseline preprocessing + stricter guided filtering",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "pre_normalize": False,
        "bg_correction": False,
        "cellpose_model": "cyto",
        "cellpose_diameter": 50.0,
        "cellpose_hist_norm": False,
        "cellpose_auto_diameter": False,
        "cellpose_invert": False,
        "aggregation_prob_thresh": None,
        "gradient_decay": 0.25,
        "aggregation_threshold_levels": 3,
        "label_refine_iters": 25,
        "guided_eps": 1e-5,
        "guided_min_protrusion": 25,
    },
]


CELLPOSE3D_METHODS = [
    {
        "id": "CP01_baseline",
        "description": "Isotropic interpolated + median 3 + Gaussian; Cellpose 3D defaults",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "normalize": True,
        "diameter": 50.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "resample": True,
        "augment": False,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP02_raw",
        "description": "Isotropic interpolated input without manual filtering",
        "median": 1,
        "gaussian_xy": 0.0,
        "gaussian_z": 0.0,
        "normalize": True,
        "diameter": 50.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "resample": True,
        "augment": False,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP03_median_only",
        "description": "Median 3 only",
        "median": 3,
        "gaussian_xy": 0.0,
        "gaussian_z": 0.0,
        "normalize": True,
        "diameter": 50.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "resample": True,
        "augment": False,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP04_gaussian_strong",
        "description": "Median 3 + strong Gaussian",
        "median": 3,
        "gaussian_xy": 3.0,
        "gaussian_z": 0.55485,
        "normalize": True,
        "diameter": 50.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "resample": True,
        "augment": False,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP05_no_normalization",
        "description": "Baseline filtering but Cellpose normalization disabled",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "normalize": False,
        "diameter": 50.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "resample": True,
        "augment": False,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP06_diameter_40",
        "description": "Cellpose 3D diameter 40",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "normalize": True,
        "diameter": 40.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "resample": True,
        "augment": False,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP07_diameter_60",
        "description": "Cellpose 3D diameter 60",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "normalize": True,
        "diameter": 60.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "resample": True,
        "augment": False,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP08_flow_threshold_0p60",
        "description": "Cellpose 3D flow threshold 0.60",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "normalize": True,
        "diameter": 50.0,
        "flow_threshold": 0.60,
        "cellprob_threshold": 0.0,
        "resample": True,
        "augment": False,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP09_cellprob_0p20",
        "description": "Cellpose 3D cell-probability threshold 0.20",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "normalize": True,
        "diameter": 50.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.20,
        "resample": True,
        "augment": False,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP10_3D_smooth_1",
        "description": "Baseline Cellpose 3D + flow3D_smooth=1",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "normalize": True,
        "diameter": 50.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "resample": True,
        "augment": False,
        "flow3D_smooth": 1.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP11_resample_off",
        "description": "Cellpose 3D with dynamics resampling disabled",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "normalize": True,
        "diameter": 50.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "resample": False,
        "augment": False,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
    {
        "id": "CP12_augment",
        "description": "Cellpose 3D with augmentation enabled",
        "median": 3,
        "gaussian_xy": 1.5,
        "gaussian_z": 0.27795,
        "normalize": True,
        "diameter": 50.0,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "resample": True,
        "augment": True,
        "flow3D_smooth": 0.0,
        "tile_overlap": 0.1,
        "bsize": 256,
        "anisotropy": 1.0,
    },
]


# =============================================================================
# BENCHMARK HELPERS
# =============================================================================

CURRENT_BENCHMARK_METHOD = None
CURRENT_BENCHMARK_CONFIG = None


def method_dict(methods):
    return {m["id"]: m for m in methods}


USEGMENT_METHOD_DICT = method_dict(USEGMENT_METHODS)
CELLPOSE3D_METHOD_DICT = method_dict(CELLPOSE3D_METHODS)


def get_methods_to_run(methods, selected):
    if RUN_ALL_METHODS:
        return methods
    wanted = set(selected)
    return [m for m in methods if m["id"] in wanted]


def save_method_config(folder, method_type, config):
    data = {
        "method_type": method_type,
        "method_id": config["id"],
        "description": config["description"],
        "config": config,
        "dataset_folders": BENCHMARK_DATASETS,
        "channels": BENCHMARK_CHANNELS,
        "xy_voxel_um": BENCHMARK_XY_UM,
        "z_voxel_um": BENCHMARK_Z_UM,
        "interpolation_order": INTERPOLATION_ORDER,
        "interpolation_method": "scipy.ndimage.zoom cubic B-spline" if INTERPOLATION_ORDER == 3 else f"scipy.ndimage.zoom spline order {INTERPOLATION_ORDER}",
        "z_zoom_factor": BENCHMARK_Z_UM / BENCHMARK_XY_UM,
    }
    save_json(os.path.join(folder, "method_config.json"), data)


def benchmark_output_folder(root, dataset, channel, timepoint, method_id):
    return os.path.join(
        root,
        dataset,
        f"channel_{channel}",
        f"t{timepoint:02d}",
        method_id,
    )


def benchmark_preprocess(volume, config):
    """Common spline interpolation + manual preprocessing used by both benchmarks.

    Returns
    -------
    original_input : ndarray
        Original anisotropic input volume.
    interpolated_input : ndarray
        Z-isotropic volume after scipy.ndimage.zoom interpolation.
    preprocessed : ndarray
        Interpolated volume after the method-specific median/Gaussian filtering.
    """
    original_input = np.asarray(volume, dtype=np.float32).copy()
    interpolated_input = original_input.copy()

    if INTERPOLATE_TO_ISOTROPIC:
        factor = BENCHMARK_Z_UM / BENCHMARK_XY_UM
        interpolated_input = zoom(
            original_input,
            (factor, 1.0, 1.0),
            order=INTERPOLATION_ORDER,
        ).astype(np.float32, copy=False)

    x = interpolated_input.copy()

    median_size = int(config.get("median", 1))
    if median_size > 1:
        x = ndimage.median_filter(x, size=median_size)

    sigma_xy = float(config.get("gaussian_xy", 0.0))
    sigma_z = float(config.get("gaussian_z", 0.0))
    if sigma_xy > 0 or sigma_z > 0:
        x = ndimage.gaussian_filter(
            x,
            sigma=(sigma_z, sigma_xy, sigma_xy),
        )

    return (
        original_input,
        interpolated_input,
        x.astype(np.float32, copy=False),
    )


def save_volume_views(volume, folder, prefix):
    """Save XY/YZ/XZ maximum and middle-slice views."""
    volume = np.asarray(volume)

    views = {
        "max": [volume.max(axis=0), volume.max(axis=1), volume.max(axis=2)],
        "mid": [
            volume[volume.shape[0] // 2],
            volume[:, volume.shape[1] // 2],
            volume[:, :, volume.shape[2] // 2],
        ],
    }

    for kind, arrs in views.items():
        fig = plt.figure(figsize=(15, 5))
        titles = ["XY / Z", "XZ / Y", "YZ / X"]
        for i, (arr, title) in enumerate(zip(arrs, titles), start=1):
            ax = fig.add_subplot(1, 3, i)
            ax.imshow(arr, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
        fig.savefig(
            os.path.join(folder, f"{prefix}_{kind}_views.png"),
            dpi=250,
            bbox_inches="tight",
        )
        plt.close(fig)


def _robust_limits(arrays, low=1.0, high=99.0):
    """Return common robust display limits for a list of image arrays."""
    finite_values = []
    for arr in arrays:
        a = np.asarray(arr)
        a = a[np.isfinite(a)]
        if a.size:
            finite_values.append(a.ravel())
    if not finite_values:
        return 0.0, 1.0
    values = np.concatenate(finite_values)
    vmin, vmax = np.percentile(values, [low, high])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin = float(np.min(values))
        vmax = float(np.max(values))
        if vmax <= vmin:
            vmax = vmin + 1.0
    return float(vmin), float(vmax)


def _high_frequency_noise(volume):
    """Estimate high-frequency image noise/texture for visualization only."""
    volume = np.asarray(volume, dtype=np.float32)
    smooth = ndimage.gaussian_filter(volume, sigma=(0.0, 1.0, 1.0))
    return volume - smooth


def save_interpolation_noise_comparison(original, interpolated, folder, prefix):
    """Save before/after spline interpolation views and high-frequency noise views.

    The three requested anatomical projections are explicitly shown:
        XY = maximum along Z
        XZ = maximum along Y
        YZ = maximum along X

    The first pair of figures shows the intensity before and after Z spline
    interpolation. The second pair shows the corresponding high-frequency
    residual (noise/texture) before and after interpolation.
    """
    original = np.asarray(original, dtype=np.float32)
    interpolated = np.asarray(interpolated, dtype=np.float32)

    original_views = [
        original.max(axis=0),
        original.max(axis=1),
        original.max(axis=2),
    ]
    interpolated_views = [
        interpolated.max(axis=0),
        interpolated.max(axis=1),
        interpolated.max(axis=2),
    ]
    titles = ["XY", "XZ", "YZ"]

    vmin, vmax = _robust_limits(original_views + interpolated_views)

    fig = plt.figure(figsize=(15, 9))
    for col, (before, after, title) in enumerate(
        zip(original_views, interpolated_views, titles), start=1
    ):
        ax = fig.add_subplot(2, 3, col)
        ax.imshow(before, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"{title} - BEFORE spline interpolation")
        ax.axis("off")

        ax = fig.add_subplot(2, 3, col + 3)
        ax.imshow(after, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(f"{title} - AFTER spline interpolation")
        ax.axis("off")

    fig.savefig(
        os.path.join(folder, f"{prefix}_intensity_before_after.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # High-frequency residuals.  These are normalized using a common symmetric
    # percentile range so changes in noise/texture are visually comparable.
    noise_original = _high_frequency_noise(original)
    noise_interpolated = _high_frequency_noise(interpolated)

    noise_original_views = [
        noise_original.max(axis=0),
        noise_original.max(axis=1),
        noise_original.max(axis=2),
    ]
    noise_interpolated_views = [
        noise_interpolated.max(axis=0),
        noise_interpolated.max(axis=1),
        noise_interpolated.max(axis=2),
    ]

    noise_values = np.concatenate([
        np.abs(np.asarray(v)).ravel()
        for v in noise_original_views + noise_interpolated_views
    ])
    noise_limit = float(np.percentile(noise_values, 99.0)) if noise_values.size else 1.0
    if not np.isfinite(noise_limit) or noise_limit <= 0:
        noise_limit = 1.0

    fig = plt.figure(figsize=(15, 9))
    for col, (before, after, title) in enumerate(
        zip(noise_original_views, noise_interpolated_views, titles), start=1
    ):
        ax = fig.add_subplot(2, 3, col)
        ax.imshow(
            before,
            cmap="gray",
            vmin=-noise_limit,
            vmax=noise_limit,
        )
        ax.set_title(f"{title} - NOISE BEFORE")
        ax.axis("off")

        ax = fig.add_subplot(2, 3, col + 3)
        ax.imshow(
            after,
            cmap="gray",
            vmin=-noise_limit,
            vmax=noise_limit,
        )
        ax.set_title(f"{title} - NOISE AFTER")
        ax.axis("off")

    fig.savefig(
        os.path.join(folder, f"{prefix}_noise_before_after.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Save a compact numeric summary so the visual comparison is not purely
    # qualitative.
    noise_stats = {
        "original_shape_zyx": list(original.shape),
        "interpolated_shape_zyx": list(interpolated.shape),
        "spline_order": int(INTERPOLATION_ORDER),
        "z_zoom_factor": float(BENCHMARK_Z_UM / BENCHMARK_XY_UM),
        "original_noise_std": float(np.std(noise_original)),
        "interpolated_noise_std": float(np.std(noise_interpolated)),
        "original_noise_mean_abs": float(np.mean(np.abs(noise_original))),
        "interpolated_noise_mean_abs": float(np.mean(np.abs(noise_interpolated))),
    }
    save_json(
        os.path.join(folder, f"{prefix}_noise_statistics.json"),
        noise_stats,
    )


def save_segmentation_views(labels, intensity, folder, prefix):
    """Save simple XY/YZ/XZ segmentation overlays."""
    labels = np.asarray(labels)
    intensity = np.asarray(intensity)

    label_views = [
        labels[labels.shape[0] // 2],
        labels[:, labels.shape[1] // 2],
        labels[:, :, labels.shape[2] // 2],
    ]
    image_views = [
        intensity[intensity.shape[0] // 2],
        intensity[:, intensity.shape[1] // 2],
        intensity[:, :, intensity.shape[2] // 2],
    ]

    fig = plt.figure(figsize=(15, 5))
    for i, (im, lab, title) in enumerate(
        zip(image_views, label_views, ["XY", "XZ", "YZ"]), start=1
    ):
        ax = fig.add_subplot(1, 3, i)
        ax.imshow(im, cmap="gray")
        if np.any(lab > 0):
            masked = np.ma.masked_where(lab == 0, lab)
            ax.imshow(masked, cmap="Spectral", alpha=0.45)
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(
        os.path.join(folder, f"{prefix}_overlay_views.png"),
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_label_outputs(labels, folder, prefix):
    labels = np.asarray(labels)
    labels = np.nan_to_num(labels, nan=0).astype(np.uint32, copy=False)

    save_exact_tiff(
        os.path.join(folder, f"{prefix}_labels.tif"),
        labels,
    )

    save_binary_tiff(
        os.path.join(folder, f"{prefix}_binary.tif"),
        labels,
    )

    save_rgb_label_tiff(
        os.path.join(folder, f"{prefix}_RGB.tif"),
        labels,
    )

    return labels


def segmentation_metrics(labels):
    labels = np.asarray(labels)
    foreground = labels > 0
    coords = np.argwhere(foreground)

    result = {
        "foreground_voxels": int(foreground.sum()),
        "unique_labels": int(len(np.unique(labels[foreground]))) if np.any(foreground) else 0,
        "shape": list(labels.shape),
    }

    if coords.size:
        result["bbox_min_zyx"] = coords.min(axis=0).tolist()
        result["bbox_max_zyx"] = coords.max(axis=0).tolist()
    else:
        result["bbox_min_zyx"] = None
        result["bbox_max_zyx"] = None

    return result


def write_method_status(folder, status, dataset, channel, timepoint, input_tif,
                        method_type, method_id, message, elapsed_s=None,
                        exception_text=None):
    payload = {
        "status": status,
        "dataset": dataset,
        "channel": channel,
        "timepoint": timepoint,
        "input_tif": input_tif,
        "method_type": method_type,
        "method_id": method_id,
        "message": message,
    }
    if elapsed_s is not None:
        payload["elapsed_seconds"] = elapsed_s
    if exception_text is not None:
        payload["exception"] = exception_text
    save_json(os.path.join(folder, "method_status.json"), payload)


def is_method_complete(folder, final_path):
    if not os.path.isfile(final_path):
        return False
    status_path = os.path.join(folder, "method_status.json")
    if not os.path.isfile(status_path):
        return False
    try:
        with open(status_path, "r", encoding="utf-8") as f:
            status = json.load(f)
        return status.get("status") == "SUCCESS"
    except Exception:
        return False


def clean_gpu():
    clear_gpu_memory_if_possible()


# =============================================================================
# u-Segment3D PARAMETER PATCHING
# =============================================================================

_ORIG_PREPROCESS_IMGS = uSegment3D.preprocess_imgs
_ORIG_CELLPOSE2D = uSegment3D.Cellpose2D_model_auto
_ORIG_GET_AGG_PARAMS = uSegment3D_params.get_2D_to_3D_aggregation_params
_ORIG_GET_POST_PARAMS = uSegment3D_params.get_postprocess_segmentation_params
_ORIG_GET_DIFF_PARAMS = uSegment3D_params.get_label_diffusion_params
_ORIG_GET_GUIDE_PARAMS = uSegment3D_params.get_guided_filter_params


def patched_preprocess_imgs(img, params=None):
    cfg = CURRENT_BENCHMARK_CONFIG or {}
    params = copy.deepcopy(params) if params is not None else params
    if params is not None:
        params["do_bg_correction"] = bool(cfg.get("bg_correction", False))
        if cfg.get("pre_normalize", False):
            p1, p99 = np.percentile(img, [1, 99])
            if p99 > p1:
                img = np.clip((img - p1) / (p99 - p1), 0, 1).astype(np.float32)
    return _ORIG_PREPROCESS_IMGS(img, params=params)


def patched_cellpose2d(img, view=None, params=None, basename=None, savefolder=None):
    """Cellpose-3-compatible replacement for u-Segment3D's Cellpose wrapper.

    u-Segment3D 0.1.7 calls the legacy Cellpose API. The benchmark environment
    therefore uses Cellpose 3.1.1.2 for this internal 2D stage. This wrapper
    preserves the probability/flow output contract expected by the direct
    u-Segment3D 2D-to-3D aggregation method.
    """
    cfg = CURRENT_BENCHMARK_CONFIG or {}
    params = copy.deepcopy(params) if params is not None else {}

    params["hist_norm"] = bool(cfg.get("cellpose_hist_norm", False))
    params["model_invert"] = bool(cfg.get("cellpose_invert", False))
    params["use_Cellpose_auto_diameter"] = bool(cfg.get("cellpose_auto_diameter", False))
    if not params["use_Cellpose_auto_diameter"]:
        params["best_diam"] = float(cfg.get("cellpose_diameter", 50.0))
    model_name = cfg.get("cellpose_model", params.get("cellpose_modelname", "cyto"))
    gpu = bool(params.get("gpu", True))

    from cellpose import models
    import importlib.metadata as importlib_metadata

    # Do not use cellpose.__version__: Cellpose 3 does not expose that
    # attribute consistently. Package metadata is the reliable check.
    installed_version = importlib_metadata.version("cellpose")
    version_major = int(installed_version.split(".")[0])

    if version_major != 3:
        raise RuntimeError(
            "This benchmark's u-Segment3D compatibility wrapper requires "
            f"Cellpose 3.x, but Cellpose {installed_version} is installed. "
            "Please use cellpose==3.1.1.2 in the segmentation_benchmark "
            "environment."
        )

    model = models.Cellpose(model_type=model_name, gpu=gpu)

    if view == "xy":
        order = (0, 1, 2, 3)
    elif view == "xz":
        order = (1, 0, 2, 3)
    elif view == "yz":
        order = (2, 0, 1, 3)
    else:
        raise ValueError("view must be 'xy', 'xz', or 'yz'")

    img_view = np.asarray(img).transpose(order)[..., 0]

    # img_view is now a stack of 2D planes. Run Cellpose independently on
    # every plane and retain the probability map and 2D flow vectors required
    # by the u-Segment3D direct method.
    all_probs = []
    all_flows = []
    all_styles = []
    diameters = []

    best_diam = params.get("best_diam", 50.0)

    if params.get("use_Cellpose_auto_diameter", False):
        # Cellpose 3 can estimate a diameter when diameter=None. Use the
        # highest-signal plane as the tuning plane, matching the intent of
        # the original u-Segment3D wrapper.
        signal = [float(np.nanmean(np.abs(im))) for im in img_view]
        test_idx = int(np.argmax(signal)) if signal else 0
        result = model.eval(
            [img_view[test_idx].astype(np.float32)],
            do_3D=False,
            flow_threshold=0.6,
            diameter=None,
            compute_masks=False,
        )
        try:
            best_diam = float(np.asarray(result[3]).ravel()[0])
        except Exception:
            best_diam = float(params.get("best_diam", 50.0))

    for plane in img_view:
        plane = np.asarray(plane, dtype=np.float32)

        if version_major >= 4:
            result = model.eval(
                [plane],
                do_3D=False,
                flow_threshold=0.6,
                diameter=best_diam,
                compute_masks=False,
            )
        else:
            cellpose_channels = params.get(
                "cellpose_channels",
                "grayscale"
            )

            # u-Segment3D labels grayscale input as the string
            # "grayscale", whereas Cellpose 3 expects [0, 0].
            if isinstance(cellpose_channels, str):
                if cellpose_channels.lower() == "grayscale":
                    cellpose_channels = [0, 0]
                else:
                    cellpose_channels = [0, 0]

            result = model.eval(
                [plane],
                channels=cellpose_channels,
                do_3D=False,
                flow_threshold=0.6,
                diameter=best_diam,
                invert=bool(params.get("model_invert", False)),
                compute_masks=False,
            )

        _, flows, styles, diams = result
        flow0 = flows[0]
        prob0 = np.asarray(flow0[2], dtype=np.float32)
        vec0 = np.asarray(flow0[1], dtype=np.float32)

        # Cellpose returns the two in-plane flow components as (2,H,W).
        # Preserve exactly that contract for u-Segment3D.
        if vec0.ndim != 3 or vec0.shape[0] < 2:
            raise RuntimeError(
                f"Unexpected Cellpose flow shape {vec0.shape} for view {view}"
            )

        all_probs.append(prob0)
        all_flows.append(vec0[:2])
        try:
            all_styles.append(np.asarray(styles[0]))
        except Exception:
            all_styles.append(np.zeros(256, dtype=np.float32))
        try:
            diameters.append(float(np.asarray(diams).ravel()[0]))
        except Exception:
            diameters.append(float(best_diam))

    all_probs = np.asarray(all_probs, dtype=np.float32)
    all_flows = np.asarray(all_flows, dtype=np.float32)  # (N,2,H,W)
    all_styles = np.asarray(all_styles)

    # Match the orientation expected by the original u-Segment3D wrapper.
    all_flows = all_flows.transpose(1, 0, 2, 3)

    if view == "xy":
        pass
    elif view == "xz":
        all_probs = all_probs.transpose(1, 0, 2)
        all_flows = all_flows.transpose(0, 2, 1, 3)
    elif view == "yz":
        all_probs = all_probs.transpose(1, 2, 0)
        all_flows = all_flows.transpose(0, 2, 3, 1)

    auto_diam = (
        np.asarray([best_diam], dtype=np.float32),
        np.asarray([], dtype=np.float32),
        float(best_diam),
    )

    return auto_diam, all_probs, all_flows, all_styles


def patched_get_agg_params(*args, **kwargs):
    params = _ORIG_GET_AGG_PARAMS(*args, **kwargs)
    cfg = CURRENT_BENCHMARK_CONFIG or {}
    params["combine_cell_probs"]["prob_thresh"] = cfg.get("aggregation_prob_thresh", None)
    params["combine_cell_probs"]["threshold_n_levels"] = int(cfg.get("aggregation_threshold_levels", 3))
    params["gradient_descent"]["gradient_decay"] = float(cfg.get("gradient_decay", 0.25))
    params["gradient_descent"]["do_mp"] = False
    return params


def patched_get_post_params(*args, **kwargs):
    params = _ORIG_GET_POST_PARAMS(*args, **kwargs)
    if "flow_consistency" in params:
        params["flow_consistency"]["n_cpu"] = 1
    return params


def patched_get_diff_params(*args, **kwargs):
    params = _ORIG_GET_DIFF_PARAMS(*args, **kwargs)
    cfg = CURRENT_BENCHMARK_CONFIG or {}
    if "diffusion" in params:
        params["diffusion"]["refine_iters"] = int(cfg.get("label_refine_iters", 25))
        params["diffusion"]["refine_alpha"] = 0.5
        params["diffusion"]["refine_clamp"] = 0.75
        params["diffusion"]["n_cpu"] = 1
    return params


def patched_get_guide_params(*args, **kwargs):
    params = _ORIG_GET_GUIDE_PARAMS(*args, **kwargs)
    cfg = CURRENT_BENCHMARK_CONFIG or {}
    if "guide_filter" in params:
        params["guide_filter"]["eps"] = float(cfg.get("guided_eps", 1e-4))
        params["guide_filter"]["min_protrusion_size"] = int(cfg.get("guided_min_protrusion", 15))
        params["guide_filter"]["adaptive_radius_bool"] = True
        params["guide_filter"]["size_factor"] = 0.5
        params["guide_filter"]["mode"] = "additive"
        params["guide_filter"]["base_dilate"] = 1
        params["guide_filter"]["base_erode"] = 0
        params["guide_filter"]["collision_erode"] = 2
        params["guide_filter"]["collision_close"] = 3
        params["guide_filter"]["collision_dilate"] = 0
        params["guide_filter"]["collision_fill_holes"] = True
        params["guide_filter"]["use_int"] = 1
        params["guide_filter"]["n_cpu"] = 1
    return params


def install_u_wrappers():
    uSegment3D.preprocess_imgs = patched_preprocess_imgs
    uSegment3D.Cellpose2D_model_auto = patched_cellpose2d
    uSegment3D_params.get_2D_to_3D_aggregation_params = patched_get_agg_params
    uSegment3D_params.get_postprocess_segmentation_params = patched_get_post_params
    uSegment3D_params.get_label_diffusion_params = patched_get_diff_params
    uSegment3D_params.get_guided_filter_params = patched_get_guide_params


def restore_u_wrappers():
    uSegment3D.preprocess_imgs = _ORIG_PREPROCESS_IMGS
    uSegment3D.Cellpose2D_model_auto = _ORIG_CELLPOSE2D
    uSegment3D_params.get_2D_to_3D_aggregation_params = _ORIG_GET_AGG_PARAMS
    uSegment3D_params.get_postprocess_segmentation_params = _ORIG_GET_POST_PARAMS
    uSegment3D_params.get_label_diffusion_params = _ORIG_GET_DIFF_PARAMS
    uSegment3D_params.get_guided_filter_params = _ORIG_GET_GUIDE_PARAMS


# =============================================================================
# DIRECT CELLPOSE 3D
# =============================================================================

_CELLPOSE3D_MODEL_CACHE = {}


def get_cellpose3d_model():
    from cellpose import models
    import importlib.metadata as importlib_metadata

    installed_version = importlib_metadata.version("cellpose")
    version_major = int(installed_version.split(".")[0])

    if version_major != 3:
        raise RuntimeError(
            "The direct Cellpose 3D benchmark requires Cellpose 3.x. "
            f"Detected Cellpose {installed_version}. "
            "Use cellpose==3.1.1.2 for this benchmark."
        )

    key = str(CELLPOSE3D_MODEL_TYPE)
    if key not in _CELLPOSE3D_MODEL_CACHE:
        kwargs = {"gpu": CELLPOSE3D_GPU}
        if CELLPOSE3D_MODEL_TYPE is not None:
            kwargs["model_type"] = CELLPOSE3D_MODEL_TYPE
        _CELLPOSE3D_MODEL_CACHE[key] = models.Cellpose(**kwargs)
    return _CELLPOSE3D_MODEL_CACHE[key]


def run_cellpose3d_method(input_volume, dataset, channel, timepoint,
                          input_tif, folder, cfg):
    print("\n============================================================")
    print(f"CELLPOSE 3D METHOD: {cfg['id']}")
    print(cfg["description"])
    print("============================================================")

    os.makedirs(folder, exist_ok=True)
    save_method_config(folder, "Cellpose3D", cfg)

    original, interpolated, preprocessed = benchmark_preprocess(
        input_volume,
        cfg,
    )

    # The benchmark wrapper already saves 00_original_input.tif, but these
    # explicit files make the interpolation stage self-contained and obvious.
    save_exact_tiff(
        os.path.join(folder, "00_original_input_before_spline.tif"),
        original,
    )
    save_volume_views(
        original,
        folder,
        "00_original_input_before_spline",
    )

    save_exact_tiff(
        os.path.join(folder, "01_spline_interpolated_input.tif"),
        interpolated,
    )
    save_volume_views(
        interpolated,
        folder,
        "01_spline_interpolated_input",
    )

    save_interpolation_noise_comparison(
        original,
        interpolated,
        folder,
        "01_spline_interpolation_noise",
    )

    save_exact_tiff(
        os.path.join(folder, "02_preprocessed_input.tif"),
        preprocessed,
    )
    save_volume_views(preprocessed, folder, "02_preprocessed_input")

    # Cellpose expects floating-point image data.
    cp_input = preprocessed.astype(np.float32, copy=False)

    model = get_cellpose3d_model()

    eval_kwargs = {
        "batch_size": 1,
        "resample": bool(cfg["resample"]),
        "channels": [0, 0],
        "channel_axis": None,
        "z_axis": 0,
        "normalize": bool(cfg["normalize"]),
        "rescale": None,
        "diameter": float(cfg["diameter"]),
        "flow_threshold": float(cfg["flow_threshold"]),
        "cellprob_threshold": float(cfg["cellprob_threshold"]),
        "do_3D": True,
        "anisotropy": float(cfg["anisotropy"]),
        "stitch_threshold": 0.0,
        "min_size": 15,
        "augment": bool(cfg["augment"]),
        "tile_overlap": float(cfg["tile_overlap"]),
        "bsize": int(cfg["bsize"]),
        "compute_masks": True,
        "progress": None,
    }

    # Cellpose 3.1 supports flow3D_smooth in eval. Keep this configurable.
    eval_kwargs["flow3D_smooth"] = float(cfg["flow3D_smooth"])

    print("Cellpose 3D eval parameters:")
    print(json.dumps(eval_kwargs, indent=2, default=str))

    try:
        result = model.eval(cp_input, **eval_kwargs)
    except TypeError as exc:
        # Compatibility fallback for a Cellpose build whose eval signature
        # does not expose flow3D_smooth.
        if "flow3D_smooth" not in str(exc):
            raise
        eval_kwargs.pop("flow3D_smooth", None)
        result = model.eval(cp_input, **eval_kwargs)

    masks, flows, styles, diams = result

    masks = np.asarray(masks).astype(np.uint32, copy=False)

    if masks.shape != preprocessed.shape:
        raise RuntimeError(
            f"Cellpose 3D returned mask shape {masks.shape}, "
            f"but input shape was {preprocessed.shape}."
        )

    if APPLY_FORBIDDEN_Z_CONSTRAINT:
        masks = constrain_forbidden_z_slices(
            masks,
            FORBIDDEN_Z_SLICES,
        )

    save_pickle(
        os.path.join(folder, "02_cellpose3d_flows_styles_diams.pkl"),
        {
            "flows": flows,
            "styles": styles,
            "diameters": diams,
        },
    )

    save_label_outputs(
        masks,
        folder,
        "03_cellpose3d_final",
    )

    save_segmentation_views(
        masks,
        preprocessed,
        folder,
        "03_cellpose3d_final",
    )

    metrics = segmentation_metrics(masks)
    save_json(
        os.path.join(folder, "03_cellpose3d_metrics.json"),
        metrics,
    )

    return metrics


# =============================================================================
# u-Segment3D METHOD RUNNER
# =============================================================================

def run_usegment_method(input_tif, dataset, channel, timepoint, folder, cfg):
    global CURRENT_BENCHMARK_METHOD
    global CURRENT_BENCHMARK_CONFIG
    global BENCHMARK_OUTPUT_ROOT
    global MEDIAN_FILTER_SIZE
    global GAUSSIAN_SIGMA_XY
    global GAUSSIAN_SIGMA_Z
    global CELLPOSE_MODEL
    global CELLPOSE_FIXED_DIAMETER
    global GRADIENT_DECAY
    global AGGREGATION_PROB_THRESHOLD

    CURRENT_BENCHMARK_METHOD = cfg["id"]
    CURRENT_BENCHMARK_CONFIG = cfg

    # Set the globals consumed by the original u-Segment3D pipeline.
    MEDIAN_FILTER_SIZE = int(cfg["median"])
    GAUSSIAN_SIGMA_XY = float(cfg["gaussian_xy"])
    GAUSSIAN_SIGMA_Z = float(cfg["gaussian_z"])
    CELLPOSE_MODEL = cfg["cellpose_model"]
    CELLPOSE_FIXED_DIAMETER = float(cfg["cellpose_diameter"])
    GRADIENT_DECAY = float(cfg["gradient_decay"])
    AGGREGATION_PROB_THRESHOLD = cfg["aggregation_prob_thresh"]

    # The original run_one_dataset creates all of its own intermediate files.
    # We simply place that complete pipeline under the method-specific folder.
    install_u_wrappers()

    try:
        run_one_dataset(
            input_tif=input_tif,
            savefolder=folder,
            timepoint=timepoint,
            dataset_name=dataset,
            channel=channel,
        )
    finally:
        restore_u_wrappers()
        CURRENT_BENCHMARK_METHOD = None
        CURRENT_BENCHMARK_CONFIG = None


# =============================================================================
# INPUT DISCOVERY FOR THE NEW BENCHMARK
# =============================================================================

def discover_benchmark_inputs():
    pattern = re.compile(
        r"^c(?P<channel>\d+)_t(?P<timepoint>\d+)\.(?:tif|tiff)$",
        re.IGNORECASE,
    )

    discovered = []

    for dataset in BENCHMARK_DATASETS:
        for channel in BENCHMARK_CHANNELS:
            folder = os.path.join(
                DATA_SPLIT_ROOT,
                dataset,
                f"channel_{channel}",
            )

            if not os.path.isdir(folder):
                print(f"WARNING: missing folder: {folder}")
                continue

            for filename in os.listdir(folder):
                m = pattern.match(filename)
                if not m:
                    continue
                if int(m.group("channel")) != channel:
                    continue
                tp = int(m.group("timepoint"))
                if TIMEPOINTS_TO_PROCESS is not None and tp not in TIMEPOINTS_TO_PROCESS:
                    continue
                discovered.append({
                    "dataset": dataset,
                    "channel": channel,
                    "timepoint": tp,
                    "input_tif": os.path.abspath(os.path.join(folder, filename)),
                })

    discovered.sort(key=lambda x: (x["dataset"], x["channel"], x["timepoint"]))
    return discovered


# =============================================================================
# ONE METHOD / ONE TIMEPOINT FAIL-SAFE WRAPPER
# =============================================================================

def run_one_benchmark_case(item, method_type, cfg):
    dataset = item["dataset"]
    channel = item["channel"]
    timepoint = item["timepoint"]
    input_tif = item["input_tif"]

    root = USEGMENT_ROOT if method_type == "uSegment3D" else CELLPOSE3D_ROOT
    folder = benchmark_output_folder(
        root,
        dataset,
        channel,
        timepoint,
        cfg["id"],
    )
    os.makedirs(folder, exist_ok=True)

    final_name = (
        "uSegment3D_Tcells_labels_postprocess-diffuse-guided_filter.tif"
        if method_type == "uSegment3D"
        else "03_cellpose3d_final_labels.tif"
    )
    final_path = os.path.join(folder, final_name)

    if SKIP_COMPLETED_METHODS and is_method_complete(folder, final_path):
        print(f"SKIP COMPLETE: {method_type} {cfg['id']} | {dataset} | ch{channel} | t{timepoint:02d}")
        return {
            "dataset": dataset,
            "channel": channel,
            "timepoint": timepoint,
            "method_type": method_type,
            "method_id": cfg["id"],
            "status": "SKIPPED_COMPLETE",
            "input_tif": input_tif,
            "output_folder": folder,
        }

    start = time.time()

    save_method_config(folder, method_type, cfg)

    if not os.path.isfile(input_tif):
        msg = "Input TIFF does not exist."
        write_method_status(
            folder, "MISSING", dataset, channel, timepoint,
            input_tif, method_type, cfg["id"], msg,
        )
        return {
            "dataset": dataset,
            "channel": channel,
            "timepoint": timepoint,
            "method_type": method_type,
            "method_id": cfg["id"],
            "status": "MISSING",
            "input_tif": input_tif,
            "output_folder": folder,
            "message": msg,
        }

    # -------------------------------------------------------------------------
    # Read once per method. This is deliberately conservative: blank images
    # are skipped before Cellpose/u-Segment3D rather than causing a crash.
    # -------------------------------------------------------------------------
    input_status, input_message, volume = inspect_input_volume(input_tif)

    if input_status == "BLANK":
        write_method_status(
            folder, "SKIPPED_BLANK", dataset, channel, timepoint,
            input_tif, method_type, cfg["id"], input_message,
            elapsed_s=time.time() - start,
        )
        return {
            "dataset": dataset,
            "channel": channel,
            "timepoint": timepoint,
            "method_type": method_type,
            "method_id": cfg["id"],
            "status": "SKIPPED_BLANK",
            "input_tif": input_tif,
            "output_folder": folder,
            "message": input_message,
        }

    if input_status == "INVALID":
        write_method_status(
            folder, "SKIPPED_INVALID", dataset, channel, timepoint,
            input_tif, method_type, cfg["id"], input_message,
            elapsed_s=time.time() - start,
        )
        return {
            "dataset": dataset,
            "channel": channel,
            "timepoint": timepoint,
            "method_type": method_type,
            "method_id": cfg["id"],
            "status": "SKIPPED_INVALID",
            "input_tif": input_tif,
            "output_folder": folder,
            "message": input_message,
        }

    try:
        # Save the exact original input once for this method.
        save_exact_tiff(
            os.path.join(folder, "00_original_input.tif"),
            volume,
        )
        save_volume_views(volume, folder, "00_original_input")

        if method_type == "uSegment3D":
            run_usegment_method(
                input_tif,
                dataset,
                channel,
                timepoint,
                folder,
                cfg,
            )
        else:
            metrics = run_cellpose3d_method(
                volume,
                dataset,
                channel,
                timepoint,
                input_tif,
                folder,
                cfg,
            )

            # Direct Cellpose already saved its final output.
            save_json(
                os.path.join(folder, "03_cellpose3d_metrics.json"),
                metrics,
            )

        elapsed = time.time() - start

        # The original u-Segment3D function has its own validation. For
        # Cellpose, confirm the expected final file exists.
        if not os.path.isfile(final_path):
            raise RuntimeError(
                f"Expected final output was not created:\n{final_path}"
            )

        write_method_status(
            folder, "SUCCESS", dataset, channel, timepoint,
            input_tif, method_type, cfg["id"],
            "Method completed successfully.",
            elapsed_s=elapsed,
        )

        print(
            f"SUCCESS: {method_type} {cfg['id']} | "
            f"{dataset} | channel_{channel} | t{timepoint:02d} | "
            f"{elapsed:.1f} s"
        )

        return {
            "dataset": dataset,
            "channel": channel,
            "timepoint": timepoint,
            "method_type": method_type,
            "method_id": cfg["id"],
            "status": "SUCCESS",
            "input_tif": input_tif,
            "output_folder": folder,
            "elapsed_seconds": elapsed,
        }

    except KeyboardInterrupt:
        elapsed = time.time() - start
        write_method_status(
            folder, "INTERRUPTED", dataset, channel, timepoint,
            input_tif, method_type, cfg["id"],
            "User interrupted the benchmark.",
            elapsed_s=elapsed,
        )
        clean_gpu()
        raise

    except Exception as exc:
        elapsed = time.time() - start
        tb = traceback.format_exc()
        with open(
            os.path.join(folder, "failure_traceback.txt"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(tb)

        write_method_status(
            folder, "FAILED", dataset, channel, timepoint,
            input_tif, method_type, cfg["id"],
            repr(exc),
            elapsed_s=elapsed,
            exception_text=tb,
        )

        print(
            f"FAILED: {method_type} {cfg['id']} | "
            f"{dataset} | channel_{channel} | t{timepoint:02d}"
        )
        print(tb)

        clean_gpu()

        return {
            "dataset": dataset,
            "channel": channel,
            "timepoint": timepoint,
            "method_type": method_type,
            "method_id": cfg["id"],
            "status": "FAILED",
            "input_tif": input_tif,
            "output_folder": folder,
            "message": repr(exc),
            "elapsed_seconds": elapsed,
        }

    finally:
        if CLEAR_GPU_BETWEEN_METHODS:
            clean_gpu()


# =============================================================================
# SUMMARY WRITING
# =============================================================================

def write_summary(summary):
    summary_path = os.path.join(
        BENCHMARK_ROOT,
        "benchmark_summary.json",
    )
    save_json(summary_path, summary)

    if WRITE_CSV_SUMMARY:
        csv_path = os.path.join(
            BENCHMARK_ROOT,
            "benchmark_summary.csv",
        )
        keys = sorted({k for row in summary for k in row.keys()})
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(summary)
        print(f"Saved CSV summary: {csv_path}")


# =============================================================================
# BENCHMARK MAIN
# =============================================================================

def benchmark_main():
    os.makedirs(BENCHMARK_ROOT, exist_ok=True)
    os.makedirs(USEGMENT_ROOT, exist_ok=True)
    os.makedirs(CELLPOSE3D_ROOT, exist_ok=True)

    selected_u = get_methods_to_run(
        USEGMENT_METHODS,
        SELECTED_USEGMENT_METHODS,
    )
    selected_cp = get_methods_to_run(
        CELLPOSE3D_METHODS,
        SELECTED_CELLPOSE_METHODS,
    )

    print("\n" + "=" * 78)
    print("3D SEGMENTATION BENCHMARK")
    print("=" * 78)
    print(f"Data root:       {DATA_SPLIT_ROOT}")
    print(f"Benchmark root:  {BENCHMARK_ROOT}")
    print(f"Datasets:        {BENCHMARK_DATASETS}")
    print(f"Channels:        {BENCHMARK_CHANNELS}")
    print(f"u-Segment3D:     {RUN_USEGMENT3D} ({len(selected_u)} methods)")
    print(f"Cellpose 3D:     {RUN_CELLPOSE3D} ({len(selected_cp)} methods)")
    print("=" * 78)

    print("\nINPUT DATA STRUCTURE EXPECTED:")
    for dataset in BENCHMARK_DATASETS:
        print(f"  {dataset}/channel_1 + channel_2")

    discovered = discover_benchmark_inputs()
    print(f"\nDiscovered {len(discovered)} TIFF timepoints across channels/datasets.")

    if not discovered:
        raise RuntimeError(
            "No input TIFFs found. Check PROJECT_ROOT/Data_split and filenames."
        )

    method_jobs = []
    if RUN_USEGMENT3D:
        method_jobs.extend(("uSegment3D", cfg) for cfg in selected_u)
    if RUN_CELLPOSE3D:
        method_jobs.extend(("Cellpose3D", cfg) for cfg in selected_cp)

    total_jobs = len(discovered) * len(method_jobs)
    print(f"Total method x timepoint jobs: {total_jobs}")
    print("A failure/blank timepoint does NOT stop the benchmark.\n")

    summary = []
    job_number = 0

    for method_type, cfg in method_jobs:
        print("\n" + "#" * 78)
        print(f"METHOD: {method_type} | {cfg['id']}")
        print(cfg["description"])
        print("#" * 78)

        for item in discovered:
            job_number += 1
            print("\n" + "-" * 78)
            print(f"JOB {job_number}/{total_jobs}")
            print(
                f"{method_type} {cfg['id']} | "
                f"{item['dataset']} | channel_{item['channel']} | "
                f"t{item['timepoint']:02d}"
            )
            print("-" * 78)

            result = run_one_benchmark_case(
                item,
                method_type,
                cfg,
            )
            summary.append(result)

            # Save summary continuously so a long benchmark remains recoverable.
            write_summary(summary)

    # Restore the original u-Segment3D functions before exit.
    restore_u_wrappers()

    print("\n" + "=" * 78)
    print("BENCHMARK COMPLETE")
    print("=" * 78)

    counts = {}
    for row in summary:
        key = row["status"]
        counts[key] = counts.get(key, 0) + 1

    for key in sorted(counts):
        print(f"{key:20s}: {counts[key]}")

    print(f"\nResults: {BENCHMARK_ROOT}")
    print(f"Summary: {os.path.join(BENCHMARK_ROOT, 'benchmark_summary.csv')}")


if __name__ == "__main__":
    benchmark_main()
