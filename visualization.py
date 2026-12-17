# =============================================================================
# FIXED-CAMERA XZ SEGMENTATION MOTION VISUALIZATION
# =============================================================================
#
# PURPOSE
# -------
# Visualize final_labels.tif across timepoints using a FIXED CAMERA looking
# directly along the Y/depth axis.
#
# THREE VIDEOS ARE CREATED:
#
#   1. Channel 1 only
#   2. Channel 2 only
#   3. Channel 1 + Channel 2 overlay
#
#
# VIEW
# ----
#
#       Screen horizontal = X
#       Screen vertical   = Z
#       Viewing direction = Y
#
# The result is therefore an X-Z side view of the 3D segmentation.
#
#
# IMPORTANT
# ---------
# The camera NEVER follows or recenters on the cell.
#
# The physical coordinate system is fixed across every timepoint.
#
# There are NO visible:
#
#       - axes
#       - tick marks
#       - labels
#       - grid lines
#       - coordinate bounds
#       - title
#
# The camera uses orthographic projection.
#
#
# INPUT STRUCTURE
# ---------------
#
# DATASET_ROOT/
#
#     channel_1/
#         t01/
#             03_final_segmentation/
#                 final_labels.tif
#         t02/
#             03_final_segmentation/
#                 final_labels.tif
#         ...
#
#     channel_2/
#         t01/
#             03_final_segmentation/
#                 final_labels.tif
#         t02/
#             03_final_segmentation/
#                 final_labels.tif
#         ...
#
#
# OUTPUT STRUCTURE
# ----------------
#
# DATASET_ROOT/
#
#     channel_1/
#         fixed_camera_xz_motion/
#             fixed_camera_xz_motion.mp4
#             frame_t01.png
#             frame_t02.png
#             ...
#
#     channel_2/
#         fixed_camera_xz_motion/
#             fixed_camera_xz_motion.mp4
#             frame_t01.png
#             frame_t02.png
#             ...
#
#     fixed_camera_xz_overlay/
#         fixed_camera_xz_overlay.mp4
#         frame_t01.png
#         frame_t02.png
#         ...
#
# =============================================================================


from pathlib import Path
import re
import shutil
import warnings

import numpy as np
import tifffile
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, FFMpegWriter
from skimage.measure import marching_cubes


# =============================================================================
# USER SETTINGS
# =============================================================================


# -----------------------------------------------------------------------------
# DATASET ROOT
# -----------------------------------------------------------------------------
#
# CHANGE THIS ONLY IF YOUR DATASET IS IN A DIFFERENT LOCATION.
#
# Expected structure:
#
# D:\test\10-14-26 nEW-01_combined\
#
#     channel_1\
#     channel_2\
#
# -----------------------------------------------------------------------------

DATASET_ROOT = Path(
    r"D:\test\10-14-26 nEW-01_combined"
)


# -----------------------------------------------------------------------------
# CHANNEL FOLDERS
# -----------------------------------------------------------------------------

CHANNEL_1_FOLDER = DATASET_ROOT / "channel_1"

CHANNEL_2_FOLDER = DATASET_ROOT / "channel_2"


# -----------------------------------------------------------------------------
# OUTPUT FOLDERS
# -----------------------------------------------------------------------------
#
# Each individual channel video is saved inside its corresponding channel.
#
# The overlay video is saved directly under the dataset root.
#
# -----------------------------------------------------------------------------

CHANNEL_1_OUTPUT_FOLDER = (
    CHANNEL_1_FOLDER
    / "fixed_camera_xz_motion"
)

CHANNEL_2_OUTPUT_FOLDER = (
    CHANNEL_2_FOLDER
    / "fixed_camera_xz_motion"
)

OVERLAY_OUTPUT_FOLDER = (
    DATASET_ROOT
    / "fixed_camera_xz_overlay"
)


# -----------------------------------------------------------------------------
# VOXEL SIZE
# -----------------------------------------------------------------------------
#
# final_labels.tif is assumed to be on the final isotropic grid:
#
#       Z = 0.1853 µm
#       Y = 0.1853 µm
#       X = 0.1853 µm
#
# TIFF array order:
#
#       Z, Y, X
#
# -----------------------------------------------------------------------------

VOXEL_SIZE_UM = 0.1853


# -----------------------------------------------------------------------------
# MARCHING CUBES
# -----------------------------------------------------------------------------
#
# 1 = maximum detail
# 2 = lower memory / faster
# 3 = faster still
#
# We keep this at 1 because the segmentation should not be visually
# coarsened during mesh generation.
#
# -----------------------------------------------------------------------------

MARCHING_CUBES_STEP = 1


# -----------------------------------------------------------------------------
# CAMERA ZOOM
# -----------------------------------------------------------------------------
#
# The camera remains fixed.
#
#       1.0 = entire volume
#       1.5 = 1.5x zoom
#       2.0 = 2x zoom
#       2.5 = 2.5x zoom
#       3.0 = 3x zoom
#
# -----------------------------------------------------------------------------

CAMERA_ZOOM = 2.5


# -----------------------------------------------------------------------------
# VIDEO SETTINGS
# -----------------------------------------------------------------------------

FPS = 4

FIGURE_WIDTH = 10
FIGURE_HEIGHT = 8


# -----------------------------------------------------------------------------
# SINGLE-CHANNEL APPEARANCE
# -----------------------------------------------------------------------------
#
# This is the variable that was missing in the previous version.
#
# It controls opacity in the individual Channel 1 and Channel 2 videos.
#
# -----------------------------------------------------------------------------

SINGLE_CHANNEL_ALPHA = 1.0

SINGLE_CHANNEL_1_COLOR = "royalblue"

SINGLE_CHANNEL_2_COLOR = "royalblue"


# -----------------------------------------------------------------------------
# OVERLAY APPEARANCE
# -----------------------------------------------------------------------------
#
# Channel 1:
#     Darker / more opaque
#
# Channel 2:
#     More transparent
#
# This allows overlapping regions to remain visually distinguishable.
#
# -----------------------------------------------------------------------------

CHANNEL_1_OVERLAY_COLOR = "navy"

CHANNEL_2_OVERLAY_COLOR = "orange"

CHANNEL_1_OVERLAY_ALPHA = 0.85

CHANNEL_2_OVERLAY_ALPHA = 0.35


# -----------------------------------------------------------------------------
# SAVE INDIVIDUAL PNG FRAMES
# -----------------------------------------------------------------------------

SAVE_PNG_FRAMES = True


# =============================================================================
# FIND TIMEPOINT FILES
# =============================================================================


def find_timepoint_files(input_folder):
    """
    Find all final_labels.tif files in:

        t01/03_final_segmentation/final_labels.tif
        t02/03_final_segmentation/final_labels.tif
        ...

    Returns
    -------
    list
        [(timepoint_number, tif_path), ...]
    """

    input_folder = Path(input_folder)

    if not input_folder.exists():
        raise FileNotFoundError(
            f"\nInput folder does not exist:\n"
            f"{input_folder}\n"
        )

    results = []

    for folder in input_folder.iterdir():

        if not folder.is_dir():
            continue

        match = re.fullmatch(
            r"t(\d+)",
            folder.name,
            flags=re.IGNORECASE
        )

        if match is None:
            continue

        timepoint = int(
            match.group(1)
        )

        tif_path = (
            folder
            / "03_final_segmentation"
            / "final_labels.tif"
        )

        if tif_path.exists():

            results.append(
                (
                    timepoint,
                    tif_path
                )
            )

    results.sort(
        key=lambda x: x[0]
    )

    return results


# =============================================================================
# LOAD SEGMENTATION
# =============================================================================


def load_binary_segmentation(tif_path):
    """
    Load final_labels.tif and convert all nonzero labels to foreground.
    """

    volume = tifffile.imread(
        str(tif_path)
    )

    if volume.ndim != 3:
        raise ValueError(
            f"\nExpected a 3D TIFF.\n"
            f"File: {tif_path}\n"
            f"Shape: {volume.shape}\n"
        )

    return volume > 0


# =============================================================================
# CREATE 3D SURFACE
# =============================================================================


def make_surface(binary):
    """
    Generate a 3D surface mesh.

    Input array:
        Z, Y, X

    marching_cubes output:
        Z, Y, X

    Returned vertices:
        X, Y, Z
    """

    if not np.any(binary):
        return None, None

    verts, faces, normals, values = marching_cubes(
        binary.astype(np.uint8),
        level=0.5,
        spacing=(
            VOXEL_SIZE_UM,
            VOXEL_SIZE_UM,
            VOXEL_SIZE_UM,
        ),
        step_size=MARCHING_CUBES_STEP,
        allow_degenerate=False,
    )

    # -------------------------------------------------------------------------
    # marching_cubes gives:
    #
    #       verts[:, 0] = Z
    #       verts[:, 1] = Y
    #       verts[:, 2] = X
    #
    # Convert to:
    #
    #       verts[:, 0] = X
    #       verts[:, 1] = Y
    #       verts[:, 2] = Z
    # -------------------------------------------------------------------------

    verts_xyz = verts[:, [2, 1, 0]]

    return verts_xyz, faces


# =============================================================================
# PREPARE CHANNEL DATA
# =============================================================================


def load_channel_surfaces(
    channel_name,
    channel_folder,
    timepoint_files,
    reference_shape,
):
    """
    Load all segmentation timepoints and generate their 3D surfaces.
    """

    print()
    print("=" * 80)
    print(f"GENERATING 3D SURFACES - {channel_name}")
    print("=" * 80)

    surfaces = []

    for index, (tp, tif_path) in enumerate(
        timepoint_files
    ):

        print()

        print(
            f"[{index + 1}/{len(timepoint_files)}] "
            f"{channel_name} - t{tp:02d}"
        )

        binary = load_binary_segmentation(
            tif_path
        )

        if binary.shape != reference_shape:
            raise ValueError(
                f"\nTimepoint dimensions do not match.\n\n"
                f"Channel: {channel_name}\n"
                f"Timepoint: t{tp:02d}\n"
                f"Expected: {reference_shape}\n"
                f"Found: {binary.shape}\n"
            )

        verts_xyz, faces = make_surface(
            binary
        )

        if verts_xyz is None:

            warnings.warn(
                f"{channel_name} t{tp:02d} "
                f"contains no foreground."
            )

        else:

            print(
                f"    Vertices: "
                f"{len(verts_xyz):,}"
            )

            print(
                f"    Faces: "
                f"{len(faces):,}"
            )

        surfaces.append(
            {
                "timepoint": tp,
                "path": tif_path,
                "verts": verts_xyz,
                "faces": faces,
            }
        )

    return surfaces


# =============================================================================
# CREATE FIXED CAMERA PARAMETERS
# =============================================================================


def calculate_camera(
    reference_shape
):
    """
    Calculate the fixed camera field of view from the entire volume.

    The camera is centered on the volume, NOT on the cell.
    """

    z_size, y_size, x_size = (
        reference_shape
    )

    x_size_um = (
        x_size * VOXEL_SIZE_UM
    )

    y_size_um = (
        y_size * VOXEL_SIZE_UM
    )

    z_size_um = (
        z_size * VOXEL_SIZE_UM
    )

    x_center = (
        x_size_um / 2.0
    )

    y_center = (
        y_size_um / 2.0
    )

    z_center = (
        z_size_um / 2.0
    )

    if CAMERA_ZOOM <= 0:
        raise ValueError(
            "CAMERA_ZOOM must be greater than zero."
        )

    camera_x_size = (
        x_size_um / CAMERA_ZOOM
    )

    camera_y_size = (
        y_size_um / CAMERA_ZOOM
    )

    camera_z_size = (
        z_size_um / CAMERA_ZOOM
    )

    camera_x_min = (
        x_center
        - camera_x_size / 2.0
    )

    camera_x_max = (
        x_center
        + camera_x_size / 2.0
    )

    camera_y_min = (
        y_center
        - camera_y_size / 2.0
    )

    camera_y_max = (
        y_center
        + camera_y_size / 2.0
    )

    camera_z_min = (
        z_center
        - camera_z_size / 2.0
    )

    camera_z_max = (
        z_center
        + camera_z_size / 2.0
    )

    camera = {
        "x_min": camera_x_min,
        "x_max": camera_x_max,
        "y_min": camera_y_min,
        "y_max": camera_y_max,
        "z_min": camera_z_min,
        "z_max": camera_z_max,
        "x_size": camera_x_size,
        "y_size": camera_y_size,
        "z_size": camera_z_size,
    }

    return camera


# =============================================================================
# APPLY FIXED CAMERA
# =============================================================================


def apply_fixed_camera(
    ax,
    camera
):
    """
    Apply the same fixed camera settings every time.
    """

    ax.set_xlim(
        camera["x_min"],
        camera["x_max"]
    )

    ax.set_ylim(
        camera["y_min"],
        camera["y_max"]
    )

    ax.set_zlim(
        camera["z_min"],
        camera["z_max"]
    )

    ax.set_box_aspect(
        (
            camera["x_size"],
            camera["y_size"],
            camera["z_size"]
        )
    )

    # -------------------------------------------------------------------------
    # Camera looks along Y.
    #
    # Screen:
    #     X = horizontal
    #     Z = vertical
    # -------------------------------------------------------------------------

    ax.view_init(
        elev=0,
        azim=-90
    )

    ax.set_proj_type(
        "ortho"
    )

    ax.set_axis_off()

    ax.set_title("")


# =============================================================================
# DRAW SINGLE SURFACE
# =============================================================================


def draw_surface(
    ax,
    data,
    color,
    alpha
):
    """
    Draw one segmentation surface.
    """

    verts = data["verts"]

    faces = data["faces"]

    if (
        verts is None
        or faces is None
    ):
        return None

    surface = ax.plot_trisurf(
        verts[:, 0],
        verts[:, 1],
        verts[:, 2],
        triangles=faces,
        color=color,
        alpha=alpha,
        linewidth=0,
        antialiased=True,
    )

    return surface


# =============================================================================
# SAVE SINGLE-CHANNEL VIDEO
# =============================================================================


def save_single_channel_video(
    channel_name,
    surfaces,
    output_folder,
    color
):
    """
    Save one fixed-camera video for one channel.
    """

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("=" * 80)
    print(f"SAVING {channel_name.upper()} VIDEO")
    print("=" * 80)

    print()
    print(
        f"Output: {output_folder}"
    )

    # =========================================================================
    # CREATE FIGURE
    # =========================================================================

    fig = plt.figure(
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT
        )
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    # =========================================================================
    # CAMERA
    # =========================================================================

    # The camera settings are calculated from the first channel's volume and
    # passed in globally through the fixed camera configuration below.
    #
    # They are applied again for every frame.
    # =========================================================================

    apply_fixed_camera(
        ax,
        FIXED_CAMERA
    )

    current_surface = None

    # =========================================================================
    # UPDATE FUNCTION
    # =========================================================================

    def update(frame_index):

        nonlocal current_surface

        data = surfaces[
            frame_index
        ]

        # ---------------------------------------------------------------------
        # Remove previous surface
        # ---------------------------------------------------------------------

        if current_surface is not None:

            current_surface.remove()

            current_surface = None

        # ---------------------------------------------------------------------
        # Draw current surface
        # ---------------------------------------------------------------------

        current_surface = draw_surface(
            ax,
            data,
            color,
            SINGLE_CHANNEL_ALPHA
        )

        # ---------------------------------------------------------------------
        # Reapply fixed camera
        # ---------------------------------------------------------------------

        apply_fixed_camera(
            ax,
            FIXED_CAMERA
        )

        if current_surface is not None:
            return [current_surface]

        return []

    # =========================================================================
    # CREATE ANIMATION
    # =========================================================================

    animation = FuncAnimation(
        fig,
        update,
        frames=len(surfaces),
        interval=1000 / FPS,
        blit=False,
        repeat=False,
    )

    # =========================================================================
    # SAVE PNG FRAMES
    # =========================================================================

    if SAVE_PNG_FRAMES:

        print()
        print("Saving PNG frames...")

        for frame_index, data in enumerate(
            surfaces
        ):

            update(
                frame_index
            )

            png_path = (
                output_folder
                / f"frame_t{data['timepoint']:02d}.png"
            )

            fig.savefig(
                png_path,
                dpi=150,
                bbox_inches="tight",
                pad_inches=0,
            )

            print(
                f"    Saved "
                f"{png_path.name}"
            )

    # =========================================================================
    # SAVE MP4
    # =========================================================================

    output_mp4 = (
        output_folder
        / "fixed_camera_xz_motion.mp4"
    )

    print()
    print("Saving MP4...")
    print()
    print(
        f"    {output_mp4}"
    )

    writer = FFMpegWriter(
        fps=FPS,
        metadata={
            "title":
                f"Fixed Camera XZ Segmentation Motion - "
                f"{channel_name}",
            "artist":
                "Python",
        },
        bitrate=5000,
    )

    animation.save(
        str(output_mp4),
        writer=writer,
        dpi=150,
    )

    plt.close(
        fig
    )

    print()
    print(
        f"{channel_name} video complete."
    )

    print(
        f"MP4: {output_mp4}"
    )


# =============================================================================
# SAVE OVERLAY VIDEO
# =============================================================================


def save_overlay_video(
    channel_1_surfaces,
    channel_2_surfaces,
    output_folder
):
    """
    Save a fixed-camera overlay video containing both channels.

    Channel 1:
        Dark navy
        Higher opacity

    Channel 2:
        Orange
        Lower opacity
    """

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("=" * 80)
    print("SAVING CHANNEL 1 + CHANNEL 2 OVERLAY VIDEO")
    print("=" * 80)

    print()
    print(
        f"Output: {output_folder}"
    )

    if len(channel_1_surfaces) != len(
        channel_2_surfaces
    ):
        raise ValueError(
            "Channel 1 and Channel 2 do not "
            "contain the same number of timepoints."
        )

    # =========================================================================
    # VERIFY TIMEPOINT MATCHING
    # =========================================================================

    for index in range(
        len(channel_1_surfaces)
    ):

        tp1 = channel_1_surfaces[
            index
        ]["timepoint"]

        tp2 = channel_2_surfaces[
            index
        ]["timepoint"]

        if tp1 != tp2:
            raise ValueError(
                f"Timepoint mismatch at index {index}: "
                f"Channel 1 = t{tp1:02d}, "
                f"Channel 2 = t{tp2:02d}"
            )

    # =========================================================================
    # CREATE FIGURE
    # =========================================================================

    fig = plt.figure(
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT
        )
    )

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    apply_fixed_camera(
        ax,
        FIXED_CAMERA
    )

    current_surface_1 = None

    current_surface_2 = None

    # =========================================================================
    # UPDATE FUNCTION
    # =========================================================================

    def update(frame_index):

        nonlocal current_surface_1
        nonlocal current_surface_2

        data_1 = channel_1_surfaces[
            frame_index
        ]

        data_2 = channel_2_surfaces[
            frame_index
        ]

        # ---------------------------------------------------------------------
        # Remove previous Channel 1 surface
        # ---------------------------------------------------------------------

        if current_surface_1 is not None:

            current_surface_1.remove()

            current_surface_1 = None

        # ---------------------------------------------------------------------
        # Remove previous Channel 2 surface
        # ---------------------------------------------------------------------

        if current_surface_2 is not None:

            current_surface_2.remove()

            current_surface_2 = None

        # ---------------------------------------------------------------------
        # Draw Channel 1
        # ---------------------------------------------------------------------

        current_surface_1 = draw_surface(
            ax,
            data_1,
            CHANNEL_1_OVERLAY_COLOR,
            CHANNEL_1_OVERLAY_ALPHA
        )

        # ---------------------------------------------------------------------
        # Draw Channel 2
        # ---------------------------------------------------------------------

        current_surface_2 = draw_surface(
            ax,
            data_2,
            CHANNEL_2_OVERLAY_COLOR,
            CHANNEL_2_OVERLAY_ALPHA
        )

        # ---------------------------------------------------------------------
        # Reapply fixed camera
        # ---------------------------------------------------------------------

        apply_fixed_camera(
            ax,
            FIXED_CAMERA
        )

        artists = []

        if current_surface_1 is not None:
            artists.append(
                current_surface_1
            )

        if current_surface_2 is not None:
            artists.append(
                current_surface_2
            )

        return artists

    # =========================================================================
    # CREATE ANIMATION
    # =========================================================================

    animation = FuncAnimation(
        fig,
        update,
        frames=len(channel_1_surfaces),
        interval=1000 / FPS,
        blit=False,
        repeat=False,
    )

    # =========================================================================
    # SAVE PNG FRAMES
    # =========================================================================

    if SAVE_PNG_FRAMES:

        print()
        print(
            "Saving overlay PNG frames..."
        )

        for frame_index in range(
            len(channel_1_surfaces)
        ):

            update(
                frame_index
            )

            tp = channel_1_surfaces[
                frame_index
            ]["timepoint"]

            png_path = (
                output_folder
                / f"frame_t{tp:02d}.png"
            )

            fig.savefig(
                png_path,
                dpi=150,
                bbox_inches="tight",
                pad_inches=0,
            )

            print(
                f"    Saved "
                f"{png_path.name}"
            )

    # =========================================================================
    # SAVE MP4
    # =========================================================================

    output_mp4 = (
        output_folder
        / "fixed_camera_xz_overlay.mp4"
    )

    print()
    print("Saving overlay MP4...")
    print()
    print(
        f"    {output_mp4}"
    )

    writer = FFMpegWriter(
        fps=FPS,
        metadata={
            "title":
                "Fixed Camera XZ Channel 1 + Channel 2 Overlay",
            "artist":
                "Python",
        },
        bitrate=5000,
    )

    animation.save(
        str(output_mp4),
        writer=writer,
        dpi=150,
    )

    plt.close(
        fig
    )

    print()
    print(
        "Overlay video complete."
    )

    print(
        f"MP4: {output_mp4}"
    )


# =============================================================================
# MAIN
# =============================================================================


def main():

    global FIXED_CAMERA

    print("=" * 80)
    print(
        "FIXED-CAMERA XZ SEGMENTATION MOTION VISUALIZATION"
    )
    print("=" * 80)

    # =========================================================================
    # CHECK FFMPEG
    # =========================================================================

    ffmpeg_path = shutil.which(
        "ffmpeg"
    )

    if ffmpeg_path is None:

        raise RuntimeError(
            "\nFFmpeg was not found on PATH.\n\n"
            "Please install FFmpeg and make sure "
            "ffmpeg.exe is available from PowerShell.\n\n"
            "Verify with:\n\n"
            "    ffmpeg -version\n"
        )

    print()
    print("FFmpeg:")
    print(
        f"    {ffmpeg_path}"
    )

    # =========================================================================
    # PRINT INPUTS
    # =========================================================================

    print()
    print("Dataset root:")
    print(
        f"    {DATASET_ROOT}"
    )

    print()
    print("Channel 1:")
    print(
        f"    {CHANNEL_1_FOLDER}"
    )

    print()
    print("Channel 2:")
    print(
        f"    {CHANNEL_2_FOLDER}"
    )

    # =========================================================================
    # FIND CHANNEL 1 TIMEPOINTS
    # =========================================================================

    print()
    print("=" * 80)
    print("FINDING CHANNEL 1 TIMEPOINTS")
    print("=" * 80)

    channel_1_files = find_timepoint_files(
        CHANNEL_1_FOLDER
    )

    if len(channel_1_files) == 0:

        raise RuntimeError(
            "\nNo Channel 1 timepoint files were found.\n\n"
            "Expected structure:\n\n"
            f"{CHANNEL_1_FOLDER}\\"
            "t01\\03_final_segmentation\\final_labels.tif\n"
            f"{CHANNEL_1_FOLDER}\\"
            "t02\\03_final_segmentation\\final_labels.tif\n"
            "..."
        )

    print()
    print(
        f"Found {len(channel_1_files)} "
        f"Channel 1 timepoints."
    )

    for tp, path in channel_1_files:

        print(
            f"    t{tp:02d}: {path}"
        )

    # =========================================================================
    # FIND CHANNEL 2 TIMEPOINTS
    # =========================================================================

    print()
    print("=" * 80)
    print("FINDING CHANNEL 2 TIMEPOINTS")
    print("=" * 80)

    channel_2_files = find_timepoint_files(
        CHANNEL_2_FOLDER
    )

    if len(channel_2_files) == 0:

        raise RuntimeError(
            "\nNo Channel 2 timepoint files were found.\n\n"
            "Expected structure:\n\n"
            f"{CHANNEL_2_FOLDER}\\"
            "t01\\03_final_segmentation\\final_labels.tif\n"
            f"{CHANNEL_2_FOLDER}\\"
            "t02\\03_final_segmentation\\final_labels.tif\n"
            "..."
        )

    print()
    print(
        f"Found {len(channel_2_files)} "
        f"Channel 2 timepoints."
    )

    for tp, path in channel_2_files:

        print(
            f"    t{tp:02d}: {path}"
        )

    # =========================================================================
    # FIND COMMON TIMEPOINTS
    # =========================================================================

    channel_1_dict = {
        tp: path
        for tp, path in channel_1_files
    }

    channel_2_dict = {
        tp: path
        for tp, path in channel_2_files
    }

    common_timepoints = sorted(
        set(channel_1_dict.keys())
        & set(channel_2_dict.keys())
    )

    if len(common_timepoints) == 0:

        raise RuntimeError(
            "\nChannel 1 and Channel 2 "
            "have no common timepoints."
        )

    print()
    print("=" * 80)
    print("COMMON TIMEPOINTS")
    print("=" * 80)

    print()
    print(
        f"Using {len(common_timepoints)} "
        f"common timepoints:"
    )

    print(
        "    "
        + ", ".join(
            f"t{tp:02d}"
            for tp in common_timepoints
        )
    )

    # =========================================================================
    # CREATE COMMON TIMEPOINT FILE LISTS
    # =========================================================================

    channel_1_common = [
        (
            tp,
            channel_1_dict[tp]
        )
        for tp in common_timepoints
    ]

    channel_2_common = [
        (
            tp,
            channel_2_dict[tp]
        )
        for tp in common_timepoints
    ]

    # =========================================================================
    # LOAD REFERENCE VOLUMES
    # =========================================================================

    first_tp = common_timepoints[0]

    first_channel_1_path = (
        channel_1_dict[first_tp]
    )

    first_channel_2_path = (
        channel_2_dict[first_tp]
    )

    first_channel_1 = (
        load_binary_segmentation(
            first_channel_1_path
        )
    )

    first_channel_2 = (
        load_binary_segmentation(
            first_channel_2_path
        )
    )

    # =========================================================================
    # CHECK CHANNEL DIMENSIONS
    # =========================================================================

    if (
        first_channel_1.shape
        != first_channel_2.shape
    ):

        raise ValueError(
            "\nChannel 1 and Channel 2 "
            "do not have identical dimensions.\n\n"
            f"Channel 1: {first_channel_1.shape}\n"
            f"Channel 2: {first_channel_2.shape}\n\n"
            "The overlay requires the two channels "
            "to use the same spatial grid."
        )

    reference_shape = (
        first_channel_1.shape
    )

    z_size, y_size, x_size = (
        reference_shape
    )

    # =========================================================================
    # PHYSICAL VOLUME DIMENSIONS
    # =========================================================================

    x_size_um = (
        x_size
        * VOXEL_SIZE_UM
    )

    y_size_um = (
        y_size
        * VOXEL_SIZE_UM
    )

    z_size_um = (
        z_size
        * VOXEL_SIZE_UM
    )

    print()
    print("=" * 80)
    print("REFERENCE VOLUME")
    print("=" * 80)

    print()
    print(
        f"Shape Z,Y,X = {reference_shape}"
    )

    print()
    print("Physical dimensions:")

    print(
        f"    X = {x_size_um:.3f} µm"
    )

    print(
        f"    Y = {y_size_um:.3f} µm"
    )

    print(
        f"    Z = {z_size_um:.3f} µm"
    )

    # =========================================================================
    # CALCULATE FIXED CAMERA
    # =========================================================================

    FIXED_CAMERA = calculate_camera(
        reference_shape
    )

    print()
    print("=" * 80)
    print("FIXED CAMERA")
    print("=" * 80)

    print()
    print("View:")
    print("    Horizontal = X")
    print("    Vertical   = Z")
    print("    Depth      = Y")

    print()
    print("Projection:")
    print("    Orthographic")

    print()
    print("Camera follows cell:")
    print("    NO")

    print()
    print(
        f"Zoom = {CAMERA_ZOOM:.2f}x"
    )

    print()
    print("Fixed field of view:")

    print(
        f"    X = "
        f"{FIXED_CAMERA['x_min']:.3f} "
        f"-> "
        f"{FIXED_CAMERA['x_max']:.3f} µm"
    )

    print(
        f"    Y = "
        f"{FIXED_CAMERA['y_min']:.3f} "
        f"-> "
        f"{FIXED_CAMERA['y_max']:.3f} µm"
    )

    print(
        f"    Z = "
        f"{FIXED_CAMERA['z_min']:.3f} "
        f"-> "
        f"{FIXED_CAMERA['z_max']:.3f} µm"
    )

    # =========================================================================
    # CHECK ALL COMMON TIMEPOINT DIMENSIONS
    # =========================================================================

    print()
    print("=" * 80)
    print("CHECKING TIMEPOINT DIMENSIONS")
    print("=" * 80)

    for tp in common_timepoints:

        channel_1_volume = (
            load_binary_segmentation(
                channel_1_dict[tp]
            )
        )

        channel_2_volume = (
            load_binary_segmentation(
                channel_2_dict[tp]
            )
        )

        if (
            channel_1_volume.shape
            != reference_shape
        ):

            raise ValueError(
                f"\nChannel 1 t{tp:02d} "
                f"has shape {channel_1_volume.shape}, "
                f"but expected {reference_shape}."
            )

        if (
            channel_2_volume.shape
            != reference_shape
        ):

            raise ValueError(
                f"\nChannel 2 t{tp:02d} "
                f"has shape {channel_2_volume.shape}, "
                f"but expected {reference_shape}."
            )

    print(
        "    All common timepoints have identical dimensions."
    )

    # =========================================================================
    # GENERATE CHANNEL 1 SURFACES
    # =========================================================================

    channel_1_surfaces = (
        load_channel_surfaces(
            "Channel 1",
            CHANNEL_1_FOLDER,
            channel_1_common,
            reference_shape,
        )
    )

    # =========================================================================
    # GENERATE CHANNEL 2 SURFACES
    # =========================================================================

    channel_2_surfaces = (
        load_channel_surfaces(
            "Channel 2",
            CHANNEL_2_FOLDER,
            channel_2_common,
            reference_shape,
        )
    )

    # =========================================================================
    # SAVE CHANNEL 1 VIDEO
    # =========================================================================

    save_single_channel_video(
        channel_name="Channel 1",
        surfaces=channel_1_surfaces,
        output_folder=CHANNEL_1_OUTPUT_FOLDER,
        color=SINGLE_CHANNEL_1_COLOR,
    )

    # =========================================================================
    # SAVE CHANNEL 2 VIDEO
    # =========================================================================

    save_single_channel_video(
        channel_name="Channel 2",
        surfaces=channel_2_surfaces,
        output_folder=CHANNEL_2_OUTPUT_FOLDER,
        color=SINGLE_CHANNEL_2_COLOR,
    )

    # =========================================================================
    # SAVE OVERLAY VIDEO
    # =========================================================================

    save_overlay_video(
        channel_1_surfaces=channel_1_surfaces,
        channel_2_surfaces=channel_2_surfaces,
        output_folder=OVERLAY_OUTPUT_FOLDER,
    )

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================

    print()
    print("=" * 80)
    print("ALL VIDEOS COMPLETE")
    print("=" * 80)

    print()
    print("Dataset:")
    print(
        f"    {DATASET_ROOT}"
    )

    print()
    print("Timepoints:")
    print(
        f"    t{common_timepoints[0]:02d}"
        f" -> "
        f"t{common_timepoints[-1]:02d}"
    )

    print()
    print("VIEW:")
    print("    Horizontal = X")
    print("    Vertical   = Z")
    print("    Depth      = Y")

    print()
    print("CAMERA:")
    print("    Fixed")
    print("    No recentering")
    print("    Looking along Y")
    print("    Orthographic")

    print()
    print(
        f"ZOOM = {CAMERA_ZOOM:.2f}x"
    )

    print()
    print("AXES / BOUNDS:")
    print("    Completely hidden")

    print()
    print("--------------------------------------------------")
    print("CHANNEL 1 VIDEO")
    print("--------------------------------------------------")

    print(
        f"    {CHANNEL_1_OUTPUT_FOLDER}"
    )

    print(
        f"    {CHANNEL_1_OUTPUT_FOLDER / 'fixed_camera_xz_motion.mp4'}"
    )

    print()
    print("--------------------------------------------------")
    print("CHANNEL 2 VIDEO")
    print("--------------------------------------------------")

    print(
        f"    {CHANNEL_2_OUTPUT_FOLDER}"
    )

    print(
        f"    {CHANNEL_2_OUTPUT_FOLDER / 'fixed_camera_xz_motion.mp4'}"
    )

    print()
    print("--------------------------------------------------")
    print("CHANNEL 1 + CHANNEL 2 OVERLAY")
    print("--------------------------------------------------")

    print(
        f"    {OVERLAY_OUTPUT_FOLDER}"
    )

    print(
        f"    {OVERLAY_OUTPUT_FOLDER / 'fixed_camera_xz_overlay.mp4'}"
    )

    print()
    print("=" * 80)


# =============================================================================
# RUN
# =============================================================================


if __name__ == "__main__":
    main()