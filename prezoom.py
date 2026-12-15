"""
===============================================================================
u-Segment3D ONLY — Col1_run1 Native-Input Benchmark
===============================================================================

PURPOSE
-------
Run ONLY the u-Segment3D pipeline on Col1_run1.

The ORIGINAL anisotropic TIFF is passed directly into u-Segment3D.

NO external scipy.ndimage.zoom() is performed before u-Segment3D.

The intended workflow is:

    ORIGINAL ANISOTROPIC TIFF
             |
             | Z = 1.0 um
             | XY = 0.1853 um
             v
    u-Segment3D preprocessing
             |
             | u-Segment3D handles its own preprocessing/rescaling
             v
    u-Segment3D Cellpose 2D
             |
             +------ XY
             |
             +------ XZ
             |
             +------ YZ
             v
    u-Segment3D 2D -> 3D aggregation
             |
             v
    FINAL 3D SEGMENTATION


DATASET
-------
Only:

    Col1_run1


CHANNELS
--------
    channel_1
    channel_2


INPUT ROOT
----------
C:/Users/PhysicNerd/Desktop/WORK/U_unwraptesting2/Data_split


OUTPUT ROOT
-----------
C:/Users/PhysicNerd/Desktop/WORK/U_unwraptesting2/
    uSegment3D_Col1_run1_native_input


IMPORTANT CELLPOSE 3 FIX
------------------------
Cellpose 3 returns flows[0] as a heterogeneous list.

Therefore:

    flow0 = flows[0]

is CORRECT.

Do NOT do:

    flow0 = np.asarray(flows[0])

because the three entries have different shapes.


VISUALIZATION OUTPUTS
---------------------
For every timepoint, the script saves:

00_original_input/
    original_input.tif
    original_input_XY.png
    original_input_XZ.png
    original_input_YZ.png

01_usegment3d_preprocessing/
    preprocessed.tif
    preprocessed_XY.png
    preprocessed_XZ.png
    preprocessed_YZ.png

02_cellpose_2d_outputs/
    XY/
        XY_input.png
        XY_masks.png
        XY_probability.png
        XY_flow.png
        XY_overlay.png
        XY_probability.npy
        XY_flow.npy
        XY_style.npy
        XY_masks.npy

    XZ/
        XZ_input.png
        XZ_masks.png
        XZ_probability.png
        XZ_flow.png
        XZ_overlay.png
        XZ_probability.npy
        XZ_flow.npy
        XZ_style.npy
        XZ_masks.npy

    YZ/
        YZ_input.png
        YZ_masks.png
        YZ_probability.png
        YZ_flow.png
        YZ_overlay.png
        YZ_probability.npy
        YZ_flow.npy
        YZ_style.npy
        YZ_masks.npy

03_final_segmentation/
    final_labels.tif
    final_binary.tif
    final_labels_RGB.tif
    final_segmentation_XY.png
    final_segmentation_XZ.png
    final_segmentation_YZ.png
    final_segmentation_3D.png

plus JSON metadata, parameters, status, and logs.


===============================================================================
"""
from __future__ import annotations

import gc
import json
import pickle
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt

from scipy import ndimage


# =============================================================================
# USER SETTINGS
# =============================================================================

PROJECT_ROOT = Path(
    "D:/"
)

INPUT_ROOT = PROJECT_ROOT / "3DTFM with Jacobelli\Hoechst, LA, and beads"

# ONLY THIS DATASET
DATASET = "10-14-26 nEW-01_combined"

OUTPUT_ROOT = (
    PROJECT_ROOT /
    "test_spline_Z_interpolation"
)

# Both channels
CHANNELS = [1, 2]

# None = process every TIFF found.
#
# For a first test you can temporarily use:
#
# TIMEPOINTS_TO_PROCESS = [1]
#
# Then change back to None for the complete run.
TIMEPOINTS_TO_PROCESS = None

# Resume behavior
SKIP_COMPLETED = True


# =============================================================================
# ORIGINAL PHYSICAL VOXEL SIZE
# =============================================================================

# Image array order:
#
#     Z, Y, X
#
# Your original microscopy data:
#
#     Z  = 1.0 um
#     XY = 0.1853 um

VOXEL_Z_UM = 1.0
VOXEL_Y_UM = 0.1853
VOXEL_X_UM = 0.1853

VOXEL_RES = [
    VOXEL_Z_UM,
    VOXEL_Y_UM,
    VOXEL_X_UM,
]


# =============================================================================
# EXTERNAL INTERPOLATION
# =============================================================================

# THIS MUST REMAIN FALSE.
#
# We are deliberately NOT doing:
#
#     scipy.ndimage.zoom(...)
#
# before calling u-Segment3D.

EXTERNAL_INTERPOLATION = True

# -----------------------------------------------------------------------------
# EXTERNAL Z INTERPOLATION FOR COMPARISON
# -----------------------------------------------------------------------------
# This benchmark uses scipy.ndimage.zoom() BEFORE u-Segment3D so that the
# effect of explicit Z interpolation can be compared against the native-input
# benchmark.
#
# Native spacing: Z = 1.0 um, XY = 0.1853 um
# Z zoom factor: 1.0 / 0.1853 = 5.396654...
# order=3 = cubic B-spline interpolation.
#
# IMPORTANT: Only the input image is interpolated. Cellpose/u-Segment3D
# settings are otherwise unchanged.
Z_INTERPOLATION_ORDER = 3
Z_INTERPOLATION_FACTOR = VOXEL_Z_UM / VOXEL_X_UM
INTERPOLATED_VOXEL_Z_UM = VOXEL_X_UM


# =============================================================================
# GPU
# =============================================================================

USE_GPU = True

# =============================================================================
# FINAL 3D VISUALIZATION
# =============================================================================

# Save a 3D surface rendering of the final u-Segment3D segmentation.
SAVE_FINAL_3D_PLOT = True

# Set True only if you want Matplotlib to open the 3D figure interactively
# at the end of each processed case. For batch benchmarking, False is safer.
SHOW_FINAL_3D_PLOT = False

# Marching-cubes step size for the 3D rendering only. This does NOT change
# the saved segmentation TIFF. A value of 2 keeps the visualization lighter.
FINAL_3D_MARCHING_CUBES_STEP = 2

# The final u-Segment3D volume is internally rescaled to approximately
# isotropic 0.1853 um voxels.
FINAL_3D_VOXEL_SIZE_UM = 0.1853


# =============================================================================
# CELLPOSE 3 SETTINGS
# =============================================================================

CELLPOSE_MODEL = "cyto"

CELLPOSE_DIAMETER = 50.0

CELLPOSE_CHANNELS = [0, 0]

MODEL_INVERT = False

CELLPOSE_FLOW_THRESHOLD = 0.4

CELLPOSE_CELLPROB_THRESHOLD = 0.0

CELLPOSE_RESAMPLE = True

CELLPOSE_AUGMENT = False

CELLPOSE_MIN_SIZE = 15


# =============================================================================
# U-SEGMENT3D SETTINGS
# =============================================================================

# These are the baseline settings used in the previous benchmark.

MEDIAN_SIZE = 3

GAUSSIAN_SIGMA_XY = 1.5

GAUSSIAN_SIGMA_Z = 0.27795

DO_BACKGROUND_CORRECTION = False

BACKGROUND_DS = 16

BACKGROUND_SIGMA = 5

NORMALIZE_MIN = 2.0

NORMALIZE_MAX = 99.8

GRADIENT_DECAY = 0.25

AGGREGATION_PROB_THRESHOLD = None

LABEL_DIFFUSION_ITERATIONS = 50

GUIDED_EPSILON = 1e-4

GUIDED_MIN_PROTRUSION = 15


# =============================================================================
# OUTPUT DIRECTORIES
# =============================================================================

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

RUN_ROOT = (
    OUTPUT_ROOT /
    DATASET
)

RUN_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# LOGGING
# =============================================================================

LOG_FILE = (
    RUN_ROOT /
    "benchmark_log.txt"
)


def log(message=""):

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    text = (
        f"[{timestamp}] "
        f"{message}"
    )

    print(
        text,
        flush=True,
    )

    with open(
        LOG_FILE,
        "a",
        encoding="utf-8",
    ) as f:

        f.write(
            text +
            "\n"
        )


# =============================================================================
# PACKAGE VERSION
# =============================================================================

def get_package_version(
    package_name,
):

    try:

        from importlib.metadata import version

        return version(
            package_name
        )

    except Exception:

        return "unknown"


# =============================================================================
# ENVIRONMENT INFORMATION
# =============================================================================

def print_environment():

    log("")
    log("=" * 80)
    log("u-Segment3D COL1_RUN1 NATIVE-INPUT BENCHMARK")
    log("=" * 80)

    log(
        f"Python: {sys.version}"
    )

    log(
        "u-Segment3D: "
        + get_package_version(
            "u-Segment3D"
        )
    )

    log(
        "Cellpose: "
        + get_package_version(
            "cellpose"
        )
    )

    log(
        "NumPy: "
        + get_package_version(
            "numpy"
        )
    )

    log(
        "SciPy: "
        + get_package_version(
            "scipy"
        )
    )

    try:

        import torch

        log(
            f"PyTorch: "
            f"{torch.__version__}"
        )

        log(
            "CUDA available: "
            f"{torch.cuda.is_available()}"
        )

        if torch.cuda.is_available():

            log(
                "GPU: "
                + torch.cuda.get_device_name(
                    0
                )
            )

    except Exception as e:

        log(
            f"PyTorch check failed: {e}"
        )

    log("")
    log(
        f"Dataset: {DATASET}"
    )

    log(
        f"Input root: {INPUT_ROOT}"
    )

    log(
        f"Output root: {RUN_ROOT}"
    )

    log("")
    log(
        "Original voxel resolution:"
    )

    log(
        f"    Z = {VOXEL_Z_UM} um"
    )

    log(
        f"    Y = {VOXEL_Y_UM} um"
    )

    log(
        f"    X = {VOXEL_X_UM} um"
    )

    log("")
    log(
        "External interpolation: "
        f"{EXTERNAL_INTERPOLATION}"
    )

    log(
        "External Z interpolation: " + str(EXTERNAL_INTERPOLATION) + "."
    )

    log("=" * 80)


# =============================================================================
# IMPORT U-SEGMENT3D
# =============================================================================

def import_usegment3d():

    log("")
    log(
        "Importing u-Segment3D..."
    )

    import segment3D
    import segment3D.usegment3d as uSegment3D
    import segment3D.parameters as uSegment3D_params

    log(
        "u-Segment3D import: SUCCESS"
    )

    return (
        segment3D,
        uSegment3D,
        uSegment3D_params,
    )


# =============================================================================
# VALIDATE CELLPOSE 3
# =============================================================================

def validate_cellpose3():

    log("")
    log(
        "Validating Cellpose 3..."
    )

    from cellpose import models

    version = get_package_version(
        "cellpose"
    )

    log(
        f"Cellpose version: {version}"
    )

    if not version.startswith("3."):

        raise RuntimeError(
            "This script expects Cellpose 3.x. "
            f"Detected: {version}"
        )

    model = models.Cellpose(
        model_type=CELLPOSE_MODEL,
        gpu=USE_GPU,
    )

    log(
        "Cellpose 3 model initialization: SUCCESS"
    )

    return model


# =============================================================================
# JSON SERIALIZATION
# =============================================================================

def json_converter(obj):

    if isinstance(
        obj,
        (
            np.integer,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
        ),
    ):

        return int(obj)

    if isinstance(
        obj,
        (
            np.floating,
            np.float16,
            np.float32,
            np.float64,
        ),
    ):

        return float(obj)

    if isinstance(
        obj,
        np.ndarray,
    ):

        return obj.tolist()

    if isinstance(
        obj,
        Path,
    ):

        return str(obj)

    return str(obj)


def save_json(
    data,
    path,
):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            default=json_converter,
        )


# =============================================================================
# INPUT DISCOVERY
# =============================================================================

def discover_timepoints(
    channel_dir,
):

    files = list(
        channel_dir.glob("*.tif")
    )

    files += list(
        channel_dir.glob("*.tiff")
    )

    return sorted(
        set(files)
    )


def extract_timepoint(
    path,
):

    import re

    match = re.search(
        r"_t(\d+)",
        path.stem.lower(),
    )

    if match is None:

        return None

    return int(
        match.group(1)
    )


# =============================================================================
# IMAGE VALIDATION
# =============================================================================

def validate_input_image(
    img,
    path,
):

    log("")
    log(
        "INPUT VALIDATION"
    )
    log("-" * 80)

    log(
        f"File: {path}"
    )

    log(
        f"Shape: {img.shape}"
    )

    log(
        f"Dtype: {img.dtype}"
    )

    log(
        f"Min: {img.min()}"
    )

    log(
        f"Max: {img.max()}"
    )

    log(
        f"Nonzero: "
        f"{np.count_nonzero(img)}"
    )

    if img.ndim != 3:

        raise ValueError(
            "Expected a 3D Z,Y,X TIFF."
        )

    if not np.isfinite(
        img
    ).all():

        raise ValueError(
            "Input contains NaN or Inf."
        )

    if not np.any(
        img
    ):

        raise ValueError(
            "Input image is completely blank."
        )

    log(
        "Input validation: PASSED"
    )


# =============================================================================
# DISPLAY NORMALIZATION
# =============================================================================

def normalize_for_display(
    image,
):

    image = np.asarray(
        image,
        dtype=np.float32,
    )

    finite = image[
        np.isfinite(image)
    ]

    if finite.size == 0:

        return np.zeros_like(
            image
        )

    lo = np.percentile(
        finite,
        1,
    )

    hi = np.percentile(
        finite,
        99,
    )

    if hi <= lo:

        return np.zeros_like(
            image
        )

    result = (
        image - lo
    ) / (
        hi - lo
    )

    return np.clip(
        result,
        0,
        1,
    )


# =============================================================================
# SAVE A SINGLE PNG
# =============================================================================

def save_png(
    image,
    path,
    title="",
    cmap="gray",
    vmin=None,
    vmax=None,
):

    image = np.asarray(
        image
    )

    plt.figure(
        figsize=(8, 8)
    )

    if vmin is None and vmax is None:

        image_display = (
            normalize_for_display(
                image
            )
        )

        plt.imshow(
            image_display,
            cmap=cmap,
            origin="lower",
        )

    else:

        plt.imshow(
            image,
            cmap=cmap,
            origin="lower",
            vmin=vmin,
            vmax=vmax,
        )

    plt.title(
        title
    )

    plt.axis(
        "off"
    )

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.05,
    )

    plt.close()


# =============================================================================
# SAVE ORIGINAL / 3D VOLUME VIEWS
# =============================================================================

def save_volume_views(
    volume,
    output_dir,
    prefix,
    title_prefix,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    volume = np.asarray(
        volume
    )

    z, y, x = volume.shape

    z_mid = z // 2
    y_mid = y // 2
    x_mid = x // 2

    xy = volume[
        z_mid,
        :,
        :,
    ]

    xz = volume[
        :,
        y_mid,
        :,
    ]

    yz = volume[
        :,
        :,
        x_mid,
    ]

    save_png(
        xy,
        output_dir /
        f"{prefix}_XY.png",
        title=f"{title_prefix} — XY",
        cmap="gray",
    )

    save_png(
        xz,
        output_dir /
        f"{prefix}_XZ.png",
        title=f"{title_prefix} — XZ",
        cmap="gray",
    )

    save_png(
        yz,
        output_dir /
        f"{prefix}_YZ.png",
        title=f"{title_prefix} — YZ",
        cmap="gray",
    )


# =============================================================================
# SAVE LABEL VIEWS
# =============================================================================

def save_label_views(
    labels,
    output_dir,
    prefix,
    title_prefix,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels = np.asarray(
        labels
    )

    z, y, x = labels.shape

    xy = labels[
        z // 2,
        :,
        :,
    ]

    xz = labels[
        :,
        y // 2,
        :,
    ]

    yz = labels[
        :,
        :,
        x // 2,
    ]

    # Show labels using a categorical-like visualization.
    save_png(
        xy,
        output_dir /
        f"{prefix}_XY.png",
        title=f"{title_prefix} — XY",
        cmap="nipy_spectral",
        vmin=0,
        vmax=max(
            1,
            int(labels.max()),
        ),
    )

    save_png(
        xz,
        output_dir /
        f"{prefix}_XZ.png",
        title=f"{title_prefix} — XZ",
        cmap="nipy_spectral",
        vmin=0,
        vmax=max(
            1,
            int(labels.max()),
        ),
    )

    save_png(
        yz,
        output_dir /
        f"{prefix}_YZ.png",
        title=f"{title_prefix} — YZ",
        cmap="nipy_spectral",
        vmin=0,
        vmax=max(
            1,
            int(labels.max()),
        ),
    )


# =============================================================================
# SAVE BINARY VIEWS
# =============================================================================

def save_binary_views(
    binary,
    output_dir,
    prefix,
    title_prefix,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    binary = np.asarray(
        binary
    )

    z, y, x = binary.shape

    views = {
        "XY": binary[
            z // 2,
            :,
            :,
        ],

        "XZ": binary[
            :,
            y // 2,
            :,
        ],

        "YZ": binary[
            :,
            :,
            x // 2,
        ],
    }

    for name, view in views.items():

        save_png(
            view,
            output_dir /
            f"{prefix}_{name}.png",
            title=f"{title_prefix} — {name}",
            cmap="gray",
            vmin=0,
            vmax=1,
        )


# =============================================================================
# SAVE U-SEGMENT3D PREPROCESSING PARAMETERS
# =============================================================================

def get_preprocessing_parameters(
    uSegment3D,
):

    params = None

    candidates = [
        "get_preprocess_params",
        "get_preprocessing_params",
        "get_preprocess_imgs_params",
    ]

    for name in candidates:

        if hasattr(
            uSegment3D,
            name,
        ):

            func = getattr(
                uSegment3D,
                name,
            )

            try:

                params = func()

                log(
                    "Obtained u-Segment3D preprocessing "
                    f"parameters using {name}()"
                )

                break

            except Exception as e:

                log(
                    f"{name}() unavailable: {e}"
                )

    return params


# =============================================================================
# BUILD PREPROCESSING PARAMETERS
# =============================================================================

def build_preprocess_params(
    uSegment3D,
):

    params = (
        get_preprocessing_parameters(
            uSegment3D
        )
    )

    if params is None:

        params = {}

    else:

        params = dict(
            params
        )

    # -------------------------------------------------------------------------
    # IMPORTANT:
    #
    # This is where we give u-Segment3D the ORIGINAL physical voxel size.
    #
    # We are NOT resampling the image here.
    # -------------------------------------------------------------------------

    if EXTERNAL_INTERPOLATION:

        # IMPORTANT:
        # u-Segment3D preprocess_imgs() computes its resize factors as:
        #
        #     zoom = factor * voxel_res
        #
        # Therefore, setting voxel_res to [0.1853, 0.1853, 0.1853]
        # with factor=1 would STILL shrink the already-interpolated image
        # by 0.1853 in every dimension. That is exactly what happened in
        # the previous run: (216,512,512) became (40,95,95), undoing the
        # external Z interpolation and heavily downsampling XY.
        #
        # The image supplied here is ALREADY isotropic and already at the
        # desired working resolution, so we must tell preprocess_imgs() to
        # perform NO spatial resizing at all. Using [1,1,1] with factor=1
        # gives zoom=[1,1,1].
        params[
            "voxel_res"
        ] = [
            1.0,
            1.0,
            1.0,
        ]

        params[
            "factor"
        ] = 1.0

    else:

        params[
            "voxel_res"
        ] = list(
            VOXEL_RES
        )

        # Native anisotropic input: let u-Segment3D internally reach
        # approximately isotropic 0.1853 um sampling.
        params[
            "factor"
        ] = 1.0 / min(VOXEL_RES)

    # -------------------------------------------------------------------------
    # Background correction
    # -------------------------------------------------------------------------

    params[
        "do_bg_correction"
    ] = (
        DO_BACKGROUND_CORRECTION
    )

    # The installed preprocess_imgs() accesses these keys directly, so
    # they must be present even when background correction is disabled.
    params[
        "bg_ds"
    ] = BACKGROUND_DS

    params[
        "bg_sigma"
    ] = BACKGROUND_SIGMA

    # -------------------------------------------------------------------------
    # Normalization
    # -------------------------------------------------------------------------

    # The installed preprocess_imgs() accesses these keys directly.
    params[
        "normalize_min"
    ] = NORMALIZE_MIN

    params[
        "normalize_max"
    ] = NORMALIZE_MAX

    # Disable temporal/image averaging for this single-volume benchmark.
    params[
        "do_avg_imgs"
    ] = False

    log("")
    log(
        "u-Segment3D preprocessing parameters:"
    )

    log(
        str(params)
    )

    return params


# =============================================================================
# RUN U-SEGMENT3D PREPROCESSING
# =============================================================================

def run_usegment_preprocessing(
    img,
    uSegment3D,
    preprocess_params,
):

    log("")
    log("=" * 80)
    log(
        "U-SEGMENT3D PREPROCESSING"
    )
    log("=" * 80)

    log(
        f"Original input shape: "
        f"{img.shape}"
    )

    log(
        f"Original voxel resolution: "
        f"{VOXEL_RES} um"
    )

    log(
        "External interpolation: " + str(EXTERNAL_INTERPOLATION)
    )

    log(
        "Calling u-Segment3D preprocess_imgs()..."
    )

    result = (
        uSegment3D.preprocess_imgs(
            img,
            preprocess_params,
        )
    )

    if isinstance(
        result,
        tuple,
    ):

        processed = result[0]

        additional_return = None

        if len(result) > 1:

            additional_return = result[1]

    else:

        processed = result

        additional_return = None

    processed = np.asarray(
        processed
    )

    # -------------------------------------------------------------------------
    # u-Segment3D can return a singleton leading dimension from its internal
    # preprocessing path.  The rest of this benchmark expects a conventional
    # 3D Z,Y,X volume.  Remove ONLY singleton dimensions; no interpolation or
    # data resampling is performed here.
    # -------------------------------------------------------------------------
    original_processed_shape = tuple(
        processed.shape
    )

    if processed.ndim != 3:

        processed = np.squeeze(
            processed
        )

    if processed.ndim != 3:

        raise ValueError(
            "u-Segment3D preprocessing returned a non-3D volume after "
            "removing singleton dimensions. "
            f"Original shape: {original_processed_shape}; "
            f"squeezed shape: {processed.shape}"
        )

    if tuple(processed.shape) != original_processed_shape:

        log(
            "Removed singleton dimension(s) from u-Segment3D "
            "preprocessing output: "
            f"{original_processed_shape} -> {processed.shape}"
        )

    log("")
    log(
        "u-Segment3D preprocessing completed."
    )

    log(
        f"Preprocessed shape: "
        f"{processed.shape}"
    )

    log(
        f"Preprocessed dtype: "
        f"{processed.dtype}"
    )

    log(
        f"Preprocessed min: "
        f"{np.nanmin(processed)}"
    )

    log(
        f"Preprocessed max: "
        f"{np.nanmax(processed)}"
    )

    if EXTERNAL_INTERPOLATION:

        expected_shape = tuple(img.shape)

        if tuple(processed.shape) != expected_shape:

            raise RuntimeError(
                "EXTERNAL_INTERPOLATION=True, but u-Segment3D "
                "changed the already-interpolated volume shape. "
                f"Expected {expected_shape}, got {tuple(processed.shape)}. "
                "The external interpolation comparison cannot continue "
                "with a spatially resized volume."
            )

        log(
            "Verified: u-Segment3D preprocessing did NOT resample "
            "the externally interpolated volume."
        )

    return (
        processed,
        additional_return,
    )


# =============================================================================
# CELLPOSE FLOW VISUALIZATION
# =============================================================================

def make_flow_visualization(
    flow_vectors,
):

    """
    Convert Cellpose 2D flow vectors into a displayable 2D image.

    Supported shapes:

        (2, H, W)
        (2, N, H, W)

    For a stack, the middle plane is used for the representative PNG.
    The full flow array is still saved separately as ``*_flow.npy``.
    """

    flow_vectors = np.asarray(
        flow_vectors,
        dtype=np.float32,
    )

    if flow_vectors.ndim == 4:

        flow_vectors = flow_vectors[
            :,
            flow_vectors.shape[1] // 2,
            :,
            :,
        ]

    if flow_vectors.ndim != 3:

        raise ValueError(
            "Expected flow shape (2,H,W) or (2,N,H,W), "
            f"got {flow_vectors.shape}"
        )

    if flow_vectors.shape[0] < 2:

        raise ValueError(
            f"Expected 2 flow components, "
            f"got {flow_vectors.shape}"
        )

    magnitude = np.sqrt(
        flow_vectors[0] ** 2 +
        flow_vectors[1] ** 2
    )

    return magnitude


# =============================================================================
# CHOOSE A 2D DISPLAY PLANE WITH THE CORRECT ORIENTATION
# =============================================================================

def select_display_plane(
    volume,
    target_shape,
    label,
):

    """
    Select the middle plane from a 2D/3D Cellpose result without
    changing its spatial orientation or resizing it.

    The display plane MUST have exactly the same (H, W) shape as the
    representative input image.  This prevents an XY probability slice
    from accidentally being overlaid on an XZ/YZ image.
    """

    arr = np.asarray(volume)
    target_shape = tuple(target_shape)

    if arr.ndim == 2:

        if tuple(arr.shape) != target_shape:
            raise RuntimeError(
                f"{label}: 2D result shape {arr.shape} does not match "
                f"the input display shape {target_shape}."
            )

        return arr, "2D"

    arr = np.squeeze(arr)

    if arr.ndim == 2:

        if tuple(arr.shape) != target_shape:
            raise RuntimeError(
                f"{label}: squeezed 2D result shape {arr.shape} does not "
                f"match the input display shape {target_shape}."
            )

        return arr, "squeezed-2D"

    if arr.ndim != 3:
        raise RuntimeError(
            f"{label}: expected a 2D or 3D result, got shape {arr.shape}."
        )

    # Try every possible stack axis.  We do NOT transpose or resize the
    # image; we only choose the axis whose remaining two dimensions match
    # the actual input display plane.
    for axis in range(3):

        plane_shape = tuple(
            arr.shape[i]
            for i in range(3)
            if i != axis
        )

        if plane_shape == target_shape:

            index = arr.shape[axis] // 2

            if axis == 0:
                plane = arr[index, :, :]
            elif axis == 1:
                plane = arr[:, index, :]
            else:
                plane = arr[:, :, index]

            return plane, f"axis-{axis}-middle"

    raise RuntimeError(
        f"{label}: could not find a 2D plane matching the input display "
        f"shape {target_shape}. Result shape was {arr.shape}."
    )


# =============================================================================
# CELLPOSE 2D
# =============================================================================

def run_cellpose_2d(
    img,
    model,
    output_dir,
):

    log("")
    log("=" * 80)
    log(
        "CELLPOSE 2D — XY / XZ / YZ"
    )
    log("=" * 80)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # The orientations below preserve the full 3D data but present each
    # orthogonal plane to Cellpose as a conventional 2D image stack.
    # -------------------------------------------------------------------------

    views = {
        "XY": img,

        "XZ": np.transpose(
            img,
            (1, 2, 0),
        ),

        "YZ": np.transpose(
            img,
            (2, 0, 1),
        ),
    }

    all_results = {}

    for view_name, view in views.items():

        log("")
        log(
            f"Running Cellpose {view_name}..."
        )

        view_dir = (
            output_dir /
            view_name
        )

        view_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ---------------------------------------------------------------------
        # Save the exact image supplied to Cellpose.
        # ---------------------------------------------------------------------

        tifffile.imwrite(
            view_dir /
            f"{view_name}_input.tif",
            view,
        )

        # Save representative view.
        #
        # Cellpose receives a stack here, so save the middle slice.
        if view.ndim == 3:

            middle = view[
                view.shape[0] // 2
            ]

        else:

            middle = view

        save_png(
            middle,
            view_dir /
            f"{view_name}_input.png",
            title=f"Cellpose {view_name} input",
            cmap="gray",
        )

        # ---------------------------------------------------------------------
        # Cellpose 3
        # ---------------------------------------------------------------------

        result = model.eval(
            view,
            channels=CELLPOSE_CHANNELS,
            z_axis=0,
            diameter=CELLPOSE_DIAMETER,
            normalize=False,
            invert=MODEL_INVERT,
            do_3D=False,
            resample=CELLPOSE_RESAMPLE,
            augment=CELLPOSE_AUGMENT,
            flow_threshold=CELLPOSE_FLOW_THRESHOLD,
            cellprob_threshold=CELLPOSE_CELLPROB_THRESHOLD,
            min_size=CELLPOSE_MIN_SIZE,
            compute_masks=True,
            progress=None,
        )

        masks, flows, styles, diameters = result

        # ---------------------------------------------------------------------
        # CRITICAL CELLPOSE 3 FIX
        # ---------------------------------------------------------------------

        # Cellpose 3 has two relevant return layouts here.
        #
        # For a single 2D image, flows is commonly:
        #     [RGB_flow, dP, cellprob]
        #
        # When Cellpose internally treats a stack as multiple 2D planes,
        # some builds/wrappers instead expose:
        #     [[RGB_flow, dP, cellprob], ...]
        #
        # The previous version assumed only the second form.  The current
        # run is clearly returning the first form because flows[0] is a
        # numpy array.  Support both forms without changing the segmentation
        # settings or the Cellpose call itself.

        if not isinstance(
            flows,
            (list, tuple),
        ):

            raise RuntimeError(
                "Unexpected Cellpose 3 flow container. "
                f"Expected list/tuple, got {type(flows)}"
            )

        if len(flows) < 3:

            raise RuntimeError(
                "Unexpected Cellpose 3 flow container. "
                f"Expected at least 3 entries, got {len(flows)}"
            )

        flow0 = flows[0]

        if isinstance(
            flow0,
            (list, tuple),
        ):

            if len(flow0) < 3:

                raise RuntimeError(
                    "Unexpected nested Cellpose 3 flow structure. "
                    f"Expected at least 3 entries, got {len(flow0)}"
                )

            raw_flow_visualization = flow0[0]
            flow_vectors = np.asarray(
                flow0[1],
                dtype=np.float32,
            )
            probability = np.asarray(
                flow0[2],
                dtype=np.float32,
            )

            log(
                f"Cellpose {view_name}: detected nested flow layout."
            )

        else:

            # Direct Cellpose 3 layout:
            # flows[0] = RGB flow visualization
            # flows[1] = raw flow vectors
            # flows[2] = cell probability
            raw_flow_visualization = flows[0]
            flow_vectors = np.asarray(
                flows[1],
                dtype=np.float32,
            )
            probability = np.asarray(
                flows[2],
                dtype=np.float32,
            )

            log(
                f"Cellpose {view_name}: detected direct flow layout."
            )

        # For 2D Cellpose applied plane-by-plane to a stack, dP is normally
        # (2,H,W) for a single plane or (2,N,H,W) for an N-plane stack.
        if flow_vectors.ndim not in (3, 4):

            raise RuntimeError(
                f"Unexpected flow shape for {view_name}: "
                f"{flow_vectors.shape}. Expected (2,H,W) or (2,N,H,W)."
            )

        if flow_vectors.shape[0] < 2:

            raise RuntimeError(
                f"Expected at least 2 flow components for {view_name}; "
                f"got {flow_vectors.shape}"
            )

        # ---------------------------------------------------------------------
        # Save masks
        # ---------------------------------------------------------------------

        masks = np.asarray(
            masks
        )

        np.save(
            view_dir /
            f"{view_name}_masks.npy",
            masks,
        )

        tifffile.imwrite(
            view_dir /
            f"{view_name}_masks.tif",
            masks.astype(
                np.uint32
            ),
        )

        # ---------------------------------------------------------------------
        # Save probability
        # ---------------------------------------------------------------------

        np.save(
            view_dir /
            f"{view_name}_probability.npy",
            probability,
        )

        tifffile.imwrite(
            view_dir /
            f"{view_name}_probability.tif",
            probability.astype(
                np.float32
            ),
        )

        # ---------------------------------------------------------------------
        # Save flow vectors
        # ---------------------------------------------------------------------

        np.save(
            view_dir /
            f"{view_name}_flow.npy",
            flow_vectors,
        )

        # ---------------------------------------------------------------------
        # Save Cellpose style
        # ---------------------------------------------------------------------

        try:

            style_array = np.asarray(
                styles[0]
            )

        except Exception:

            style_array = np.zeros(
                256,
                dtype=np.float32,
            )

        np.save(
            view_dir /
            f"{view_name}_style.npy",
            style_array,
        )

        # ---------------------------------------------------------------------
        # Save diameter information
        # ---------------------------------------------------------------------

        try:

            diameter_value = float(
                np.asarray(
                    diameters
                ).ravel()[0]
            )

        except Exception:

            diameter_value = float(
                CELLPOSE_DIAMETER
            )

        save_json(
            {
                "diameter": diameter_value,

                "cellpose_model": CELLPOSE_MODEL,

                "cellpose_gpu": USE_GPU,

                "flow_threshold": (
                    CELLPOSE_FLOW_THRESHOLD
                ),

                "cellprob_threshold": (
                    CELLPOSE_CELLPROB_THRESHOLD
                ),
            },

            view_dir /
            f"{view_name}_parameters.json",
        )

        # ---------------------------------------------------------------------
        # SAVE PNG VISUALIZATIONS
        # ---------------------------------------------------------------------

        # Determine representative masks/probability/flow slices.
        #
        # Cellpose 2D may return:
        #
        #     (H,W)
        #
        # or:
        #
        #     (N,H,W)
        #
        # depending on the input arrangement.

        mask_display, mask_display_source = select_display_plane(
            masks,
            middle.shape,
            f"{view_name} masks",
        )

        probability_display, probability_display_source = (
            select_display_plane(
                probability,
                middle.shape,
                f"{view_name} probability",
            )
        )

        log(
            f"{view_name} display alignment: "
            f"input={middle.shape}, "
            f"mask={mask_display.shape} ({mask_display_source}), "
            f"probability={probability_display.shape} "
            f"({probability_display_source})"
        )

        flow_magnitude = (
            make_flow_visualization(
                flow_vectors
            )
        )

        # ---------------------------------------------------------------------
        # Raw Cellpose flow RGB visualization
        # ---------------------------------------------------------------------

        try:

            flow_rgb = np.asarray(
                raw_flow_visualization
            )

            if (
                flow_rgb.ndim == 3
                and flow_rgb.shape[-1] in (3, 4)
            ):

                plt.figure(
                    figsize=(8, 8)
                )

                plt.imshow(
                    flow_rgb
                )

                plt.title(
                    f"Cellpose {view_name} "
                    "raw flow visualization"
                )

                plt.axis(
                    "off"
                )

                plt.tight_layout()

                plt.savefig(
                    view_dir /
                    f"{view_name}_flow_RGB.png",
                    dpi=200,
                    bbox_inches="tight",
                    pad_inches=0.05,
                )

                plt.close()

        except Exception as e:

            log(
                f"Could not save raw flow RGB for "
                f"{view_name}: {e}"
            )

        # ---------------------------------------------------------------------
        # Masks
        # ---------------------------------------------------------------------

        save_png(
            mask_display,
            view_dir /
            f"{view_name}_masks.png",
            title=f"Cellpose {view_name} masks",
            cmap="nipy_spectral",
            vmin=0,
            vmax=max(
                1,
                int(
                    np.max(
                        mask_display
                    )
                ),
            ),
        )

        # ---------------------------------------------------------------------
        # Probability
        # ---------------------------------------------------------------------

        # Cellpose cell probability is NOT necessarily restricted to 0..1.
        # It is a score/logit-like quantity, so using the raw image range
        # can make the biologically relevant positive pixels look nearly
        # invisible.  Use a robust display range while preserving the raw
        # probability values saved above.
        probability_finite = probability_display[
            np.isfinite(probability_display)
        ]

        if probability_finite.size > 0:

            probability_vmin = float(
                np.percentile(
                    probability_finite,
                    1.0,
                )
            )

            probability_vmax = float(
                np.percentile(
                    probability_finite,
                    99.0,
                )
            )

            if probability_vmax <= probability_vmin:
                probability_vmin = float(
                    np.min(probability_finite)
                )
                probability_vmax = float(
                    np.max(probability_finite)
                )

            if probability_vmax <= probability_vmin:
                probability_vmax = probability_vmin + 1.0

        else:

            probability_vmin = -1.0
            probability_vmax = 1.0

        save_png(
            probability_display,
            view_dir /
            f"{view_name}_probability.png",
            title=f"Cellpose {view_name} cell probability",
            cmap="viridis",
            vmin=probability_vmin,
            vmax=probability_vmax,
        )

        # ---------------------------------------------------------------------
        # Probability highlight overlay
        # ---------------------------------------------------------------------

        # This is the important visualization fix: the previous overlay only
        # drew the segmentation contour.  It did NOT display the Cellpose
        # probability values at all.  Here we explicitly color pixels whose
        # Cellpose probability is above the configured cellprob threshold.

        probability_threshold = float(
            CELLPOSE_CELLPROB_THRESHOLD
        )

        positive_probability = np.asarray(
            probability_display,
            dtype=np.float32,
        )

        probability_alpha = np.zeros_like(
            positive_probability,
            dtype=np.float32,
        )

        valid_probability = np.isfinite(
            positive_probability
        )

        highlighted = (
            valid_probability
            & (positive_probability > probability_threshold)
        )

        if np.any(highlighted):

            highlighted_values = positive_probability[
                highlighted
            ]

            highlight_min = float(
                np.min(highlighted_values)
            )
            highlight_max = float(
                np.percentile(
                    highlighted_values,
                    99.0,
                )
            )

            if highlight_max <= highlight_min:
                highlight_max = float(
                    np.max(highlighted_values)
                )

            if highlight_max <= highlight_min:
                highlight_max = highlight_min + 1.0

            probability_alpha[highlighted] = np.clip(
                (
                    positive_probability[highlighted]
                    - highlight_min
                )
                /
                (
                    highlight_max
                    - highlight_min
                ),
                0.20,
                0.95,
            )

        else:

            highlight_min = probability_threshold
            highlight_max = probability_threshold + 1.0

        if tuple(mask_display.shape) != tuple(middle.shape):
            raise RuntimeError(
                f"{view_name}: mask display shape {mask_display.shape} "
                f"does not match input shape {middle.shape}."
            )

        if tuple(probability_display.shape) != tuple(middle.shape):
            raise RuntimeError(
                f"{view_name}: probability display shape "
                f"{probability_display.shape} does not match input shape "
                f"{middle.shape}."
            )

        plt.figure(
            figsize=(8, 8)
        )

        plt.imshow(
            normalize_for_display(
                middle
            ),
            cmap="gray",
            origin="lower",
        )

        probability_image = np.ma.masked_where(
            ~highlighted,
            positive_probability,
        )

        probability_plot = plt.imshow(
            probability_image,
            cmap="viridis",
            origin="lower",
            alpha=probability_alpha,
            vmin=highlight_min,
            vmax=highlight_max,
        )

        plt.contour(
            mask_display > 0,
            levels=[0.5],
            linewidths=0.7,
        )

        plt.colorbar(
            probability_plot,
            fraction=0.046,
            pad=0.04,
            label="Cellpose cell probability",
        )

        plt.title(
            f"Cellpose {view_name} "
            "probability + segmentation overlay"
        )

        plt.axis(
            "off"
        )

        plt.tight_layout()

        plt.savefig(
            view_dir /
            f"{view_name}_probability_overlay.png",
            dpi=200,
            bbox_inches="tight",
            pad_inches=0.05,
        )

        plt.close()

        # ---------------------------------------------------------------------
        # Flow magnitude
        # ---------------------------------------------------------------------

        save_png(
            flow_magnitude,
            view_dir /
            f"{view_name}_flow.png",
            title=f"Cellpose {view_name} flow magnitude",
            cmap="magma",
        )

        # ---------------------------------------------------------------------
        # Overlay
        # ---------------------------------------------------------------------

        plt.figure(
            figsize=(8, 8)
        )

        plt.imshow(
            normalize_for_display(
                middle
            ),
            cmap="gray",
            origin="lower",
        )

        plt.contour(
            mask_display > 0,
            levels=[0.5],
            linewidths=0.7,
        )

        plt.title(
            f"Cellpose {view_name} "
            "segmentation overlay"
        )

        plt.axis(
            "off"
        )

        plt.tight_layout()

        plt.savefig(
            view_dir /
            f"{view_name}_overlay.png",
            dpi=200,
            bbox_inches="tight",
            pad_inches=0.05,
        )

        plt.close()

        # ---------------------------------------------------------------------
        # Save complete raw flow object for inspection.
        # ---------------------------------------------------------------------

        try:

            with open(
                view_dir /
                f"{view_name}_raw_flow_object.pkl",
                "wb",
            ) as f:

                pickle.dump(
                    flow0,
                    f,
                )

        except Exception as e:

            log(
                f"Could not save raw flow object: {e}"
            )

        all_results[
            view_name
        ] = {
            "masks": masks,
            "probability": probability,
            "flow": flow_vectors,
            "style": style_array,
            "diameter": diameter_value,
        }

        log(
            f"{view_name} Cellpose complete."
        )

        log(
            f"  Masks shape: {masks.shape}"
        )

        log(
            f"  Probability shape: "
            f"{probability.shape}"
        )

        try:
            p = np.asarray(
                probability,
                dtype=np.float32,
            )
            finite_p = p[np.isfinite(p)]
            if finite_p.size:
                log(
                    f"  Probability min/max: "
                    f"{finite_p.min():.6f} / {finite_p.max():.6f}"
                )
                log(
                    f"  Probability mean: "
                    f"{finite_p.mean():.6f}"
                )
                log(
                    f"  Probability > 0: "
                    f"{np.count_nonzero(finite_p > 0)} / {finite_p.size}"
                )
                log(
                    f"  Probability > CELLPOSE_CELLPROB_THRESHOLD "
                    f"({CELLPOSE_CELLPROB_THRESHOLD}): "
                    f"{np.count_nonzero(finite_p > CELLPOSE_CELLPROB_THRESHOLD)} / {finite_p.size}"
                )
        except Exception as e:
            log(
                f"  Could not calculate probability statistics: {e}"
            )

        log(
            f"  Flow shape: "
            f"{flow_vectors.shape}"
        )

        log(
            f"  Diameter: "
            f"{diameter_value}"
        )

    log("")
    log(
        "Cellpose XY/XZ/YZ completed."
    )

    return all_results


# =============================================================================
# SAVE COMBINED CELLPOSE RESULTS
# =============================================================================

def save_cellpose_summary(
    results,
    output_dir,
):

    summary = {}

    for name, data in results.items():

        summary[name] = {
            "masks_shape": list(
                data["masks"].shape
            ),

            "probability_shape": list(
                data["probability"].shape
            ),

            "flow_shape": list(
                data["flow"].shape
            ),

            "diameter": data[
                "diameter"
            ],
        }

    save_json(
        summary,
        output_dir /
        "cellpose_summary.json",
    )


# =============================================================================
# CONVERT CELLPOSE PROBABILITIES/FLOWS FOR AGGREGATION
# =============================================================================

def prepare_aggregation_inputs(
    cellpose_results,
):

    # Cellpose was run on three orthogonal stack orientations:
    #
    #   XY = (Z, Y, X)
    #   XZ = (Y, Z, X)
    #   YZ = (X, Z, Y)
    #
    # u-Segment3D's direct method expects ALL probability volumes to be
    # expressed back in the common (Z, Y, X) volume coordinate system.
    # The previous version passed the XZ and YZ arrays without undoing the
    # orthogonal-view transpose.  That produced three different array shapes
    # inside var_combine(), which caused:
    #   "setting an array element with a sequence"
    #
    # The same coordinate restoration is required for the Cellpose dP flow
    # arrays.  This follows the orientation handling used by u-Segment3D's
    # own Cellpose2D_model_auto wrapper.

    probability_xy = np.asarray(
        cellpose_results["XY"]["probability"],
        dtype=np.float32,
    )

    probability_xz = np.asarray(
        cellpose_results["XZ"]["probability"],
        dtype=np.float32,
    ).transpose(2, 0, 1)

    probability_yz = np.asarray(
        cellpose_results["YZ"]["probability"],
        dtype=np.float32,
    ).transpose(1, 2, 0)

    probabilities = [
        probability_xy,
        probability_xz,
        probability_yz,
    ]

    # Cellpose flow arrays are stored as (2, stack, H, W) in this script.
    # Restore all three views to (2, Z, Y, X), which is the layout expected
    # by aggregate_2D_to_3D_segmentation_direct_method().
    flow_xy = np.asarray(
        cellpose_results["XY"]["flow"],
        dtype=np.float32,
    )

    flow_xz = np.asarray(
        cellpose_results["XZ"]["flow"],
        dtype=np.float32,
    ).transpose(0, 3, 1, 2)

    flow_yz = np.asarray(
        cellpose_results["YZ"]["flow"],
        dtype=np.float32,
    ).transpose(0, 2, 3, 1)

    flows = [
        flow_xy,
        flow_xz,
        flow_yz,
    ]

    log("")
    log("Aggregation input shapes after coordinate restoration:")
    log(f"  XY probability: {probability_xy.shape}")
    log(f"  XZ probability: {probability_xz.shape}")
    log(f"  YZ probability: {probability_yz.shape}")
    log(f"  XY flow:        {flow_xy.shape}")
    log(f"  XZ flow:        {flow_xz.shape}")
    log(f"  YZ flow:        {flow_yz.shape}")

    expected_shape = probability_xy.shape

    for name, probability in zip(
        ["XZ", "YZ"],
        probabilities[1:],
    ):
        if probability.shape != expected_shape:
            raise RuntimeError(
                "u-Segment3D aggregation probability shape mismatch after "
                f"orientation restoration: XY={expected_shape}, "
                f"{name}={probability.shape}."
            )

    for name, flow in zip(
        ["XY", "XZ", "YZ"],
        flows,
    ):
        if flow.ndim != 4 or flow.shape[0] < 2:
            raise RuntimeError(
                f"Unexpected {name} flow shape after orientation restoration: "
                f"{flow.shape}. Expected (2, Z, Y, X)."
            )
        if flow.shape[1:] != expected_shape:
            raise RuntimeError(
                f"{name} flow/probability mismatch: flow={flow.shape}, "
                f"probability={expected_shape}."
            )

    return (
        probabilities,
        flows,
    )


# =============================================================================
# U-SEGMENT3D AGGREGATION
# =============================================================================

def run_usegment_aggregation(
    probabilities,
    flows,
    uSegment3D,
    uSegment3D_params,
):

    log("")
    log("=" * 80)
    log(
        "U-SEGMENT3D 2D -> 3D AGGREGATION"
    )
    log("=" * 80)

    aggregation_params = (
        uSegment3D_params
        .get_2D_to_3D_aggregation_params()
    )

    # -------------------------------------------------------------------------
    # Gradient decay
    # -------------------------------------------------------------------------

    try:

        aggregation_params[
            "gradient_descent"
        ][
            "gradient_decay"
        ] = GRADIENT_DECAY

    except Exception as e:

        log(
            "Could not modify gradient decay: "
            f"{e}"
        )

    # -------------------------------------------------------------------------
    # Probability threshold
    # -------------------------------------------------------------------------

    if (
        AGGREGATION_PROB_THRESHOLD
        is not None
    ):

        try:

            aggregation_params[
                "combine_cell_probs"
            ][
                "prob_thresh"
            ] = (
                AGGREGATION_PROB_THRESHOLD
            )

        except Exception as e:

            log(
                "Could not modify probability "
                f"threshold: {e}"
            )

    # -------------------------------------------------------------------------
    # Disable multiprocessing where supported.
    # -------------------------------------------------------------------------

    for section_name in [
        "gradient_descent",
        "combine_cell_probs",
    ]:

        if (
            section_name
            in aggregation_params
        ):

            section = (
                aggregation_params[
                    section_name
                ]
            )

            if (
                "do_mp"
                in section
            ):

                section[
                    "do_mp"
                ] = False

    saveable_params = (
        aggregation_params
    )

    log(
        "Aggregation parameters:"
    )

    log(
        str(
            saveable_params
        )
    )

    log("")
    log(
        "Running u-Segment3D "
        "direct-method aggregation..."
    )

    result = (
        uSegment3D
        .aggregate_2D_to_3D_segmentation_direct_method(
            probabilities,
            flows,
            aggregation_params,
            savefolder=None,
            basename=None,
        )
    )

    if isinstance(
        result,
        tuple,
    ):

        labels = result[0]

        extra = (
            result[1:]
        )

    else:

        labels = result

        extra = None

    labels = np.asarray(
        labels
    )

    log("")
    log(
        "Aggregation completed."
    )

    log(
        f"Output shape: "
        f"{labels.shape}"
    )

    log(
        f"Output dtype: "
        f"{labels.dtype}"
    )

    log(
        f"Maximum label: "
        f"{labels.max()}"
    )

    log(
        f"Foreground voxels: "
        f"{np.count_nonzero(labels)}"
    )

    return (
        labels,
        extra,
        aggregation_params,
    )


# =============================================================================
# SAVE FINAL LABEL OUTPUTS
# =============================================================================

def save_final_outputs(
    labels,
    case_dir,
):

    output_dir = (
        case_dir /
        "03_final_segmentation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels = np.asarray(
        labels
    )

    # -------------------------------------------------------------------------
    # Exact label TIFF
    # -------------------------------------------------------------------------

    label_path = (
        output_dir /
        "final_labels.tif"
    )

    tifffile.imwrite(
        label_path,
        labels.astype(
            np.uint32
        ),
    )

    # -------------------------------------------------------------------------
    # Binary TIFF
    # -------------------------------------------------------------------------

    binary = (
        labels > 0
    ).astype(
        np.uint8
    )

    binary_path = (
        output_dir /
        "final_binary.tif"
    )

    tifffile.imwrite(
        binary_path,
        binary,
    )

    # -------------------------------------------------------------------------
    # RGB labels
    # -------------------------------------------------------------------------

    from skimage.color import label2rgb

    rgb_slices = []

    for z in range(
        labels.shape[0]
    ):

        rgb = label2rgb(
            labels[z],
            bg_label=0,
        )

        rgb = (
            np.clip(
                rgb,
                0,
                1,
            )
            * 255
        ).astype(
            np.uint8
        )

        rgb_slices.append(
            rgb
        )

    rgb_volume = np.stack(
        rgb_slices,
        axis=0,
    )

    rgb_path = (
        output_dir /
        "final_labels_RGB.tif"
    )

    tifffile.imwrite(
        rgb_path,
        rgb_volume,
    )

    # -------------------------------------------------------------------------
    # PNG views
    # -------------------------------------------------------------------------

    save_label_views(
        labels,
        output_dir,
        "final_segmentation",
        "Final u-Segment3D labels",
    )

    save_binary_views(
        binary,
        output_dir,
        "final_binary",
        "Final u-Segment3D binary",
    )

    # 3D surface visualization of the final segmentation.
    # This does not alter the segmentation TIFFs.
    final_3d_path = save_final_3d_visualization(
        labels,
        output_dir,
    )

    log("")
    log(
        "Final outputs saved:"
    )

    log(
        f"  Labels: {label_path}"
    )

    log(
        f"  Binary: {binary_path}"
    )

    log(
        f"  RGB: {rgb_path}"
    )

    if final_3d_path is not None:

        log(
            f"  3D surface: {final_3d_path}"
        )

    else:

        log(
            "  3D surface: NOT CREATED"
        )

    return (
        label_path,
        binary_path,
        rgb_path,
    )


# =============================================================================
# FINAL 3D SURFACE VISUALIZATION
# =============================================================================

def save_final_3d_visualization(
    labels,
    output_dir,
):

    """
    Save a 3D surface rendering of the final label volume.

    IMPORTANT:
        This is visualization only. The segmentation TIFF is never modified.

    The final u-Segment3D volume is approximately isotropic after the
    internal preprocessing/rescaling step, so the surface is rendered using
    FINAL_3D_VOXEL_SIZE_UM for X/Y/Z spacing.
    """

    if not SAVE_FINAL_3D_PLOT:

        return None

    labels = np.asarray(
        labels
    )

    binary = (
        labels > 0
    )

    if not np.any(binary):

        log(
            "Final 3D visualization skipped: segmentation is empty."
        )

        return None

    output_path = (
        output_dir /
        "final_segmentation_3D.png"
    )

    try:

        from skimage.measure import marching_cubes
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        log("")
        log("Creating final 3D segmentation visualization...")

        # Marching cubes is used only to create the visualization surface.
        # The original saved label volume is untouched.
        verts, faces, _, _ = marching_cubes(
            binary.astype(np.uint8),
            level=0.5,
            spacing=(
                FINAL_3D_VOXEL_SIZE_UM,
                FINAL_3D_VOXEL_SIZE_UM,
                FINAL_3D_VOXEL_SIZE_UM,
            ),
            step_size=FINAL_3D_MARCHING_CUBES_STEP,
            allow_degenerate=False,
        )

        # Convert from array order (Z,Y,X) to plotting coordinates (X,Y,Z).
        verts_xyz = verts[:, [2, 1, 0]]

        fig = plt.figure(
            figsize=(10, 10),
        )

        ax = fig.add_subplot(
            111,
            projection="3d",
        )

        mesh = Poly3DCollection(
            verts_xyz[faces],
            alpha=0.75,
            linewidths=0.05,
        )

        # Keep the final segmentation visually distinct without changing any
        # segmentation values.
        mesh.set_facecolor("steelblue")
        mesh.set_edgecolor("none")

        ax.add_collection3d(
            mesh
        )

        x_min, x_max = verts_xyz[:, 0].min(), verts_xyz[:, 0].max()
        y_min, y_max = verts_xyz[:, 1].min(), verts_xyz[:, 1].max()
        z_min, z_max = verts_xyz[:, 2].min(), verts_xyz[:, 2].max()

        ax.set_xlim(
            40,
            60,
        )

        ax.set_ylim(
            40,
            60,
        )

        ax.set_zlim(
            10,
            25,
        )

        # Matplotlib 3D aspect is not automatically equal. Explicitly use the
        # physical extents so the cell is not visually stretched by the plot.
        ax.set_box_aspect(
            (
                max(x_max - x_min, 1e-6),
                max(y_max - y_min, 1e-6),
                max(z_max - z_min, 1e-6),
            )
        )

        ax.set_xlabel(
            "X (um)"
        )

        ax.set_ylabel(
            "Y (um)"
        )

        ax.set_zlabel(
            "Z (um)"
        )

        ax.set_title(
            "Final u-Segment3D 3D Segmentation"
        )

        # A useful default viewing angle for a cell-like object.
        ax.view_init(
            elev=25,
            azim=45,
        )

        plt.tight_layout()

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight",
        )

        if SHOW_FINAL_3D_PLOT:

            plt.show()

        plt.close(
            fig
        )

        log(
            f"  3D surface: {output_path}"
        )

        log(
            f"  3D surface vertices: {len(verts_xyz)}"
        )

        log(
            f"  3D surface triangles: {len(faces)}"
        )

        return output_path

    except Exception as e:

        log(
            f"Final 3D visualization failed: {e}"
        )

        traceback.print_exc()

        return None


# =============================================================================
# FINAL METRICS
# =============================================================================

def segmentation_metrics(
    labels,
):

    labels = np.asarray(
        labels
    )

    foreground = (
        labels > 0
    )

    coords = np.argwhere(
        foreground
    )

    metrics = {
        "shape": list(
            labels.shape
        ),

        "dtype": str(
            labels.dtype
        ),

        "foreground_voxels": int(
            foreground.sum()
        ),

        "unique_labels_including_zero": int(
            len(
                np.unique(
                    labels
                )
            )
        ),

        "nonzero_labels": int(
            len(
                np.unique(
                    labels[
                        labels > 0
                    ]
                )
            )
        ),
    }

    if coords.size > 0:

        metrics[
            "bbox_min_zyx"
        ] = coords.min(
            axis=0
        ).tolist()

        metrics[
            "bbox_max_zyx"
        ] = coords.max(
            axis=0
        ).tolist()

    else:

        metrics[
            "bbox_min_zyx"
        ] = None

        metrics[
            "bbox_max_zyx"
        ] = None

    return metrics


# =============================================================================
# CLEAN GPU
# =============================================================================

def clean_gpu():

    gc.collect()

    try:

        import torch

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

            try:

                torch.cuda.ipc_collect()

            except Exception:

                pass

    except Exception:

        pass


# =============================================================================
# PROCESS ONE TIMEPOINT
# =============================================================================

def process_case(
    input_path,
    channel,
    timepoint,
    uSegment3D,
    uSegment3D_params,
    cellpose_model,
):

    case_dir = (
        RUN_ROOT /
        f"channel_{channel}" /
        f"t{timepoint:02d}"
    )

    case_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_path = (
        case_dir /
        "status.json"
    )

    start_time = datetime.now()

    log("")
    log("")
    log("#" * 80)
    log(
        f"PROCESSING "
        f"{DATASET} | "
        f"CHANNEL {channel} | "
        f"T{timepoint:02d}"
    )
    log(
        f"Input: {input_path}"
    )
    log("#" * 80)

    status = {
        "dataset": DATASET,
        "channel": channel,
        "timepoint": timepoint,
        "input": str(
            input_path
        ),
        "status": "running",
        "started": start_time.isoformat(),
    }

    save_json(
        status,
        status_path,
    )

    try:

        # =====================================================================
        # 00 — ORIGINAL INPUT
        # =====================================================================

        img = tifffile.imread(
            input_path
        )

        img = np.asarray(
            img
        )

        validate_input_image(
            img,
            input_path,
        )

        # ---------------------------------------------------------------------
        # OPTIONAL EXTERNAL Z INTERPOLATION
        # ---------------------------------------------------------------------
        # Apply cubic B-spline interpolation only along Z. X and Y are left
        # unchanged. This creates an approximately isotropic input volume for
        # the explicit-interpolation comparison run.
        if EXTERNAL_INTERPOLATION:

            original_shape_before_zoom = tuple(img.shape)

            log("")
            log("EXTERNAL Z INTERPOLATION")
            log("-" * 80)
            log(
                f"Original shape: {original_shape_before_zoom}"
            )
            log(
                f"Z interpolation factor: {Z_INTERPOLATION_FACTOR:.9f}"
            )
            log(
                f"Spline interpolation order: {Z_INTERPOLATION_ORDER}"
            )
            log(
                "Interpolation axes: Z only"
            )

            img = ndimage.zoom(
                img,
                zoom=(Z_INTERPOLATION_FACTOR, 1.0, 1.0),
                order=Z_INTERPOLATION_ORDER,
                mode="nearest",
                prefilter=True,
            )

            img = np.asarray(
                img,
                dtype=np.float32,
            )

            log(
                f"Interpolated shape: {img.shape}"
            )
            log(
                f"Interpolated voxel resolution: "
                f"Z = {INTERPOLATED_VOXEL_Z_UM} um, "
                f"Y = {VOXEL_Y_UM} um, "
                f"X = {VOXEL_X_UM} um"
            )
            log("External Z interpolation completed.")

        else:

            log("External Z interpolation disabled.")

        validate_input_image(
            img,
            input_path,
        )

        original_dir = (
            case_dir /
            "00_original_input"
        )

        original_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        original_tiff = (
            original_dir /
            "original_input.tif"
        )

        tifffile.imwrite(
            original_tiff,
            img,
        )

        save_volume_views(
            img,
            original_dir,
            "original_input",
            "Original anisotropic input",
        )

        save_json(
            {
                "shape_zyx": list(
                    img.shape
                ),

                "dtype": str(
                    img.dtype
                ),

                "voxel_resolution_um_zyx": list(
                    VOXEL_RES
                ),

                "external_interpolation": EXTERNAL_INTERPOLATION,

                "note": (
                    "This is the original TIFF. "
                    "No external interpolation was applied."
                ),
            },

            original_dir /
            "original_input_metadata.json",
        )

        # =====================================================================
        # 01 — U-SEGMENT3D PREPROCESSING
        # =====================================================================

        preprocess_dir = (
            case_dir /
            "01_usegment3d_preprocessing"
        )

        preprocess_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        preprocess_params = (
            build_preprocess_params(
                uSegment3D
            )
        )

        save_json(
            preprocess_params,
            preprocess_dir /
            "preprocessing_parameters.json",
        )

        processed, additional_return = (
            run_usegment_preprocessing(
                img,
                uSegment3D,
                preprocess_params,
            )
        )

        processed_tiff = (
            preprocess_dir /
            "preprocessed.tif"
        )

        tifffile.imwrite(
            processed_tiff,
            processed,
        )

        save_volume_views(
            processed,
            preprocess_dir,
            "preprocessed",
            "u-Segment3D preprocessed",
        )

        save_json(
            {
                "original_shape_zyx": list(
                    img.shape
                ),

                "preprocessed_shape_zyx": list(
                    processed.shape
                ),

                "original_voxel_resolution_um_zyx": list(
                    VOXEL_RES
                ),

                "external_interpolation": EXTERNAL_INTERPOLATION,

                "uSegment3D_internal_preprocessing": True,

                "preprocessed_dtype": str(
                    processed.dtype
                ),

                "preprocessed_min": float(
                    np.nanmin(
                        processed
                    )
                ),

                "preprocessed_max": float(
                    np.nanmax(
                        processed
                    )
                ),

                "additional_return_type": (
                    str(
                        type(
                            additional_return
                        )
                    )
                ),
            },

            preprocess_dir /
            "preprocessing_result_metadata.json",
        )

        # =====================================================================
        # 02 — CELLPOSE 2D
        # =====================================================================

        cellpose_dir = (
            case_dir /
            "02_cellpose_2d_outputs"
        )

        cellpose_results = (
            run_cellpose_2d(
                processed,
                cellpose_model,
                cellpose_dir,
            )
        )

        save_cellpose_summary(
            cellpose_results,
            cellpose_dir,
        )

        # =====================================================================
        # 03 — U-SEGMENT3D AGGREGATION
        # =====================================================================

        probabilities, flows = (
            prepare_aggregation_inputs(
                cellpose_results
            )
        )

        labels, aggregation_extra, aggregation_params = (
            run_usegment_aggregation(
                probabilities,
                flows,
                uSegment3D,
                uSegment3D_params,
            )
        )

        # -----------------------------------------------------------------
        # Diagnose whether aggregation actually produced a segmentation.
        # -----------------------------------------------------------------
        labels = np.asarray(labels)
        log(
            "FINAL SEGMENTATION STATISTICS"
        )
        log(
            f"  Final labels shape: {labels.shape}"
        )
        log(
            f"  Final labels dtype: {labels.dtype}"
        )
        log(
            f"  Final labels min/max: {labels.min()} / {labels.max()}"
        )
        log(
            f"  Final foreground voxels: {np.count_nonzero(labels)}"
        )
        log(
            f"  Number of labeled objects: {len(np.unique(labels)) - (1 if np.any(labels == 0) else 0)}"
        )

        final_dir = (
            case_dir /
            "03_final_segmentation"
        )

        # Ensure the final-output directory exists before writing
        # aggregation parameters and final segmentation files.
        final_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_json(
            aggregation_params,
            final_dir /
            "aggregation_parameters.json",
        )

        # Save aggregation extras
        try:

            with open(
                final_dir /
                "aggregation_extra.pkl",
                "wb",
            ) as f:

                pickle.dump(
                    aggregation_extra,
                    f,
                )

        except Exception as e:

            log(
                f"Could not save aggregation extra: {e}"
            )

        # =====================================================================
        # FINAL OUTPUTS
        # =====================================================================

        (
            label_path,
            binary_path,
            rgb_path,
        ) = save_final_outputs(
            labels,
            case_dir,
        )

        metrics = (
            segmentation_metrics(
                labels
            )
        )

        # =====================================================================
        # FINAL METADATA
        # =====================================================================

        elapsed = (
            datetime.now() -
            start_time
        ).total_seconds()

        final_metadata = {

            "dataset": DATASET,

            "channel": channel,

            "timepoint": timepoint,

            "input_path": str(
                input_path
            ),

            "original_input_tiff": str(
                original_tiff
            ),

            "usegment3d_preprocessed_tiff": str(
                processed_tiff
            ),

            "final_labels_tiff": str(
                label_path
            ),

            "final_binary_tiff": str(
                binary_path
            ),

            "final_rgb_tiff": str(
                rgb_path
            ),

            "original_shape_zyx": list(
                img.shape
            ),

            "preprocessed_shape_zyx": list(
                processed.shape
            ),

            "final_label_shape_zyx": list(
                labels.shape
            ),

            "original_dtype": str(
                img.dtype
            ),

            "preprocessed_dtype": str(
                processed.dtype
            ),

            "voxel_resolution_um_zyx": list(
                VOXEL_RES
            ),

            "external_interpolation": EXTERNAL_INTERPOLATION,

            "uSegment3D_internal_rescaling": True,

            "cellpose_version": get_package_version(
                "cellpose"
            ),

            "cellpose_model": CELLPOSE_MODEL,

            "cellpose_gpu": USE_GPU,

            "cellpose_diameter": CELLPOSE_DIAMETER,

            "cellpose_flow_threshold": (
                CELLPOSE_FLOW_THRESHOLD
            ),

            "cellpose_cellprob_threshold": (
                CELLPOSE_CELLPROB_THRESHOLD
            ),

            "cellpose_resample": (
                CELLPOSE_RESAMPLE
            ),

            "cellpose_augment": (
                CELLPOSE_AUGMENT
            ),

            "median_size": MEDIAN_SIZE,

            "gaussian_sigma_xy": (
                GAUSSIAN_SIGMA_XY
            ),

            "gaussian_sigma_z": (
                GAUSSIAN_SIGMA_Z
            ),

            "background_correction": (
                DO_BACKGROUND_CORRECTION
            ),

            "gradient_decay": (
                GRADIENT_DECAY
            ),

            "final_metrics": metrics,

            "elapsed_seconds": elapsed,

            "timestamp": (
                datetime.now().isoformat()
            ),

            "important_note": (
                "The input was explicitly Z-interpolated with cubic B-spline zoom before u-Segment3D. " + str(EXTERNAL_INTERPOLATION) + "."
            ),
        }

        save_json(
            final_metadata,
            case_dir /
            "final_metadata.json",
        )

        # =====================================================================
        # COMPLETE STATUS
        # =====================================================================

        status = {
            "dataset": DATASET,

            "channel": channel,

            "timepoint": timepoint,

            "input": str(
                input_path
            ),

            "status": "complete",

            "started": (
                start_time.isoformat()
            ),

            "completed": (
                datetime.now().isoformat()
            ),

            "elapsed_seconds": elapsed,

            "original_shape": list(
                img.shape
            ),

            "preprocessed_shape": list(
                processed.shape
            ),

            "final_shape": list(
                labels.shape
            ),

            "metrics": metrics,
        }

        save_json(
            status,
            status_path,
        )

        # =====================================================================
        # PRINT SUCCESS
        # =====================================================================

        log("")
        log("=" * 80)
        log(
            "SUCCESS"
        )
        log("=" * 80)

        log(
            f"Dataset: {DATASET}"
        )

        log(
            f"Channel: {channel}"
        )

        log(
            f"Timepoint: t{timepoint:02d}"
        )

        log(
            f"Original shape: "
            f"{img.shape}"
        )

        log(
            f"u-Segment3D preprocessing shape: "
            f"{processed.shape}"
        )

        log(
            f"Final segmentation shape: "
            f"{labels.shape}"
        )

        log(
            f"Nonzero labels: "
            f"{metrics['nonzero_labels']}"
        )

        log(
            f"Foreground voxels: "
            f"{metrics['foreground_voxels']}"
        )

        log(
            f"Elapsed: "
            f"{elapsed:.2f} seconds"
        )

        log(
            f"Output directory: "
            f"{case_dir}"
        )

        return True

    except Exception as e:

        elapsed = (
            datetime.now() -
            start_time
        ).total_seconds()

        log("")
        log("=" * 80)
        log(
            "FAILED"
        )
        log("=" * 80)

        log(
            f"Dataset: {DATASET}"
        )

        log(
            f"Channel: {channel}"
        )

        log(
            f"Timepoint: t{timepoint:02d}"
        )

        log(
            f"Error: {e}"
        )

        traceback.print_exc()

        status = {
            "dataset": DATASET,

            "channel": channel,

            "timepoint": timepoint,

            "input": str(
                input_path
            ),

            "status": "failed",

            "error": str(
                e
            ),

            "traceback": traceback.format_exc(),

            "elapsed_seconds": elapsed,

            "timestamp": (
                datetime.now().isoformat()
            ),
        }

        save_json(
            status,
            status_path,
        )

        return False

    finally:

        clean_gpu()


# =============================================================================
# MAIN
# =============================================================================

def main():

    print_environment()

    # -------------------------------------------------------------------------
    # Import u-Segment3D
    # -------------------------------------------------------------------------

    (
        segment3D,
        uSegment3D,
        uSegment3D_params,
    ) = import_usegment3d()

    # -------------------------------------------------------------------------
    # Validate Cellpose
    # -------------------------------------------------------------------------

    cellpose_model = (
        validate_cellpose3()
    )

    # -------------------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------------------

    dataset_dir = (
        INPUT_ROOT /
        DATASET
    )

    if not dataset_dir.exists():

        raise FileNotFoundError(
            "Dataset directory does not exist:\n"
            f"{dataset_dir}"
        )

    log("")
    log("=" * 80)
    log(
        "DATASET DISCOVERY"
    )
    log("=" * 80)

    log(
        f"Dataset: {DATASET}"
    )

    log(
        f"Dataset directory: "
        f"{dataset_dir}"
    )

    all_results = []

    # =========================================================================
    # CHANNEL LOOP
    # =========================================================================

    for channel in CHANNELS:

        channel_dir = (
            dataset_dir /
            f"channel_{channel}"
        )

        if not channel_dir.exists():

            log(
                f"WARNING: Missing channel directory: "
                f"{channel_dir}"
            )

            continue

        files = (
            discover_timepoints(
                channel_dir
            )
        )

        log("")
        log(
            f"Channel {channel}: "
            f"{len(files)} TIFF files found."
        )

        # ---------------------------------------------------------------------
        # Optional timepoint filter
        # ---------------------------------------------------------------------

        if (
            TIMEPOINTS_TO_PROCESS
            is not None
        ):

            files = [
                path
                for path in files
                if extract_timepoint(
                    path
                )
                in TIMEPOINTS_TO_PROCESS
            ]

        log(
            f"Channel {channel}: "
            f"{len(files)} TIFF files selected."
        )

        # =====================================================================
        # TIMEPOINT LOOP
        # =====================================================================

        for input_path in files:

            timepoint = (
                extract_timepoint(
                    input_path
                )
            )

            if timepoint is None:

                log(
                    f"WARNING: Could not determine "
                    f"timepoint from {input_path.name}. "
                    "Skipping."
                )

                continue

            case_dir = (
                RUN_ROOT /
                f"channel_{channel}" /
                f"t{timepoint:02d}"
            )

            status_path = (
                case_dir /
                "status.json"
            )

            # -----------------------------------------------------------------
            # Resume
            # -----------------------------------------------------------------

            if (
                SKIP_COMPLETED
                and status_path.exists()
            ):

                try:

                    with open(
                        status_path,
                        "r",
                        encoding="utf-8",
                    ) as f:

                        previous_status = (
                            json.load(f)
                        )

                    if (
                        previous_status.get(
                            "status"
                        )
                        == "complete"
                    ):

                        log(
                            f"Skipping completed: "
                            f"channel_{channel} "
                            f"t{timepoint:02d}"
                        )

                        all_results.append(
                            previous_status
                        )

                        continue

                except Exception:

                    pass

            # -----------------------------------------------------------------
            # Process
            # -----------------------------------------------------------------

            success = process_case(
                input_path=input_path,

                channel=channel,

                timepoint=timepoint,

                uSegment3D=uSegment3D,

                uSegment3D_params=(
                    uSegment3D_params
                ),

                cellpose_model=(
                    cellpose_model
                ),
            )

            all_results.append(
                {
                    "dataset": DATASET,

                    "channel": channel,

                    "timepoint": timepoint,

                    "success": success,
                }
            )

    # =========================================================================
    # SUMMARY
    # =========================================================================

    summary_path = (
        RUN_ROOT /
        "benchmark_summary.json"
    )

    successful = sum(
        1
        for result in all_results
        if (
            result.get(
                "success"
            ) is True
            or result.get(
                "status"
            ) == "complete"
        )
    )

    failed = sum(
        1
        for result in all_results
        if (
            result.get(
                "success"
            ) is False
            or result.get(
                "status"
            ) == "failed"
        )
    )

    save_json(
        {
            "dataset": DATASET,

            "input_root": str(
                INPUT_ROOT
            ),

            "output_root": str(
                RUN_ROOT
            ),

            "channels": CHANNELS,

            "voxel_resolution_um_zyx": list(
                VOXEL_RES
            ),

            "external_interpolation": EXTERNAL_INTERPOLATION,

            "uSegment3D_internal_rescaling": True,

            "successful_cases": successful,

            "failed_cases": failed,

            "results": all_results,

            "completed": (
                datetime.now().isoformat()
            ),
        },

        summary_path,
    )

    # =========================================================================
    # FINAL MESSAGE
    # =========================================================================

    log("")
    log("")
    log("=" * 80)
    log(
        "U-SEGMENT3D COL1_RUN1 BENCHMARK COMPLETE"
    )
    log("=" * 80)

    log(
        f"Successful cases: "
        f"{successful}"
    )

    log(
        f"Failed cases: "
        f"{failed}"
    )

    log(
        f"Summary: "
        f"{summary_path}"
    )

    log("")
    log(
        "IMPORTANT:"
    )

    log(
        "Original anisotropic TIFFs were supplied "
        "directly to u-Segment3D."
    )

    log(
        "External scipy.ndimage.zoom() was used only for the explicit Z-interpolation comparison."
    )

    log(
        "u-Segment3D preprocessing handled the "
        "internal image rescaling/preprocessing."
    )

    log("")
    log(
        "Every major stage has numerical outputs "
        "and PNG visualizations."
    )

    log("=" * 80)


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":

    main()