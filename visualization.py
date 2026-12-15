# =============================================================================
# FIXED-CAMERA XZ SEGMENTATION MOTION VISUALIZATION
# =============================================================================
#
# PURPOSE
# -------
# Visualize final_labels.tif across timepoints using a FIXED CAMERA looking
# directly along the Y/depth axis.
#
# VIEW:
#
#       Screen horizontal = X
#       Screen vertical   = Z
#       Viewing direction = Y
#
# The result is therefore an X-Z side view of the 3D segmentation.
#
# IMPORTANT:
# -----------
# The camera NEVER follows or recenters on the cell.
#
# The physical coordinate system is fixed across every timepoint.
#
# There are NO visible:
#       - axes
#       - tick marks
#       - labels
#       - grid lines
#       - coordinate bounds
#       - title
#
# The camera uses orthographic projection.
#
# INPUT STRUCTURE:
#
#   channel_1/
#       t01/
#           03_final_segmentation/
#               final_labels.tif
#       t02/
#           03_final_segmentation/
#               final_labels.tif
#       t03/
#           03_final_segmentation/
#               final_labels.tif
#       ...
#
# OUTPUT:
#
#   channel_1/
#       fixed_camera_xz_motion/
#           fixed_camera_xz_motion.mp4
#           frame_t01.png
#           frame_t02.png
#           ...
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
# INPUT CHANNEL FOLDER
# -----------------------------------------------------------------------------
#
# Point this to ANY channel folder.
#
# Example:
#
#   D:\test\10-14-26 nEW-01_combined\channel_1
#
# For channel 2:
#
#   D:\test\10-14-26 nEW-01_combined\channel_2
#
# -----------------------------------------------------------------------------

INPUT_CHANNEL_FOLDER = Path(
    r"D:\uSegment3D_Col2_run1_native_input\Col2_run1\channel_2"
)


# -----------------------------------------------------------------------------
# OUTPUT FOLDER
# -----------------------------------------------------------------------------

OUTPUT_FOLDER = (
    INPUT_CHANNEL_FOLDER
    / "fixed_camera_xz_motion"
)


# -----------------------------------------------------------------------------
# VOXEL SIZE
# -----------------------------------------------------------------------------
#
# final_labels.tif is assumed to be on your final isotropic grid:
#
#       Z = 0.1853 µm
#       Y = 0.1853 µm
#       X = 0.1853 µm
#
# TIFF array order is assumed to be:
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
# -----------------------------------------------------------------------------

MARCHING_CUBES_STEP = 2


# -----------------------------------------------------------------------------
# CAMERA ZOOM
# -----------------------------------------------------------------------------
#
# This controls how much the fixed camera is zoomed in.
#
#       1.0 = entire volume
#       1.25 = slightly zoomed in
#       1.5 = 1.5x zoom
#       2.0 = 2x zoom
#       2.5 = 2.5x zoom
#       3.0 = 3x zoom
#
# IMPORTANT:
#
# The camera remains FIXED.
#
# Increasing this does NOT make the camera follow the cell.
# It simply reduces the fixed field of view around the center of the volume.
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
# SURFACE APPEARANCE
# -----------------------------------------------------------------------------

SURFACE_ALPHA = 1.0

SURFACE_COLOR = "royalblue"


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
        List of:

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
# MAIN
# =============================================================================

def main():

    print("=" * 80)
    print("FIXED-CAMERA XZ SEGMENTATION MOTION VISUALIZATION")
    print("=" * 80)

    # =========================================================================
    # CHECK FFMPEG
    # =========================================================================
    #
    # Do this before performing the expensive marching-cubes calculations.
    #
    # =========================================================================

    ffmpeg_path = shutil.which(
        "ffmpeg"
    )

    if ffmpeg_path is None:

        raise RuntimeError(
            "\nFFmpeg was not found on PATH.\n\n"
            "Install FFmpeg with:\n\n"
            "    conda install -c conda-forge ffmpeg\n\n"
            "Then verify with:\n\n"
            "    ffmpeg -version\n"
        )

    print()
    print("FFmpeg:")
    print(
        f"    {ffmpeg_path}"
    )

    # =========================================================================
    # INPUT
    # =========================================================================

    print()
    print("Input channel:")
    print(
        f"    {INPUT_CHANNEL_FOLDER}"
    )

    # =========================================================================
    # CAMERA SETTINGS
    # =========================================================================

    print()
    print("Camera:")
    print("    View = XZ")
    print("    Horizontal = X")
    print("    Vertical = Z")
    print("    Viewing direction = Y")
    print("    Projection = Orthographic")
    print("    Camera follows cell = NO")
    print(
        f"    Zoom = {CAMERA_ZOOM:.2f}x"
    )

    # =========================================================================
    # FIND TIMEPOINTS
    # =========================================================================

    timepoint_files = find_timepoint_files(
        INPUT_CHANNEL_FOLDER
    )

    if len(timepoint_files) == 0:

        raise RuntimeError(
            "\nNo timepoint files were found.\n\n"
            "Expected structure:\n\n"
            f"{INPUT_CHANNEL_FOLDER}\\"
            "t01\\03_final_segmentation\\final_labels.tif\n"
            f"{INPUT_CHANNEL_FOLDER}\\"
            "t02\\03_final_segmentation\\final_labels.tif\n"
            "..."
        )

    print()
    print(
        f"Found {len(timepoint_files)} timepoints:"
    )

    for tp, path in timepoint_files:

        print(
            f"    t{tp:02d}: {path}"
        )

    # =========================================================================
    # CREATE OUTPUT FOLDER
    # =========================================================================

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("Output:")
    print(
        f"    {OUTPUT_FOLDER}"
    )

    # =========================================================================
    # LOAD FIRST TIMEPOINT
    # =========================================================================

    first_tp, first_path = (
        timepoint_files[0]
    )

    first_volume = load_binary_segmentation(
        first_path
    )

    reference_shape = first_volume.shape

    z_size, y_size, x_size = (
        reference_shape
    )

    # =========================================================================
    # PHYSICAL VOLUME DIMENSIONS
    # =========================================================================

    x_size_um = (
        x_size * VOXEL_SIZE_UM
    )

    y_size_um = (
        y_size * VOXEL_SIZE_UM
    )

    z_size_um = (
        z_size * VOXEL_SIZE_UM
    )

    print()
    print("Reference volume:")
    print(
        f"    Shape Z,Y,X = {reference_shape}"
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
    # CALCULATE FIXED CAMERA WINDOW
    # =========================================================================
    #
    # The zoom is centered on the CENTER OF THE ENTIRE VOLUME.
    #
    # This is deliberately NOT based on the cell.
    #
    # Therefore:
    #
    #       cell moves
    #             ↓
    #       camera stays still
    #
    # =========================================================================

    x_center = (
        x_size_um / 2.0
    )

    y_center = (
        y_size_um / 2.0
    )

    z_center = (
        z_size_um / 2.0
    )

    # -------------------------------------------------------------------------
    # Prevent invalid zoom values
    # -------------------------------------------------------------------------

    if CAMERA_ZOOM <= 0:

        raise ValueError(
            "CAMERA_ZOOM must be greater than zero."
        )

    # -------------------------------------------------------------------------
    # Calculate zoomed physical dimensions
    # -------------------------------------------------------------------------

    camera_x_size = (
        x_size_um / CAMERA_ZOOM
    )

    camera_y_size = (
        y_size_um / CAMERA_ZOOM
    )

    camera_z_size = (
        z_size_um / CAMERA_ZOOM
    )

    # -------------------------------------------------------------------------
    # Fixed X limits
    # -------------------------------------------------------------------------

    camera_x_min = (
        x_center
        - camera_x_size / 2.0
    )

    camera_x_max = (
        x_center
        + camera_x_size / 2.0
    )

    # -------------------------------------------------------------------------
    # Fixed Y limits
    # -------------------------------------------------------------------------

    camera_y_min = (
        y_center
        - camera_y_size / 2.0
    )

    camera_y_max = (
        y_center
        + camera_y_size / 2.0
    )

    # -------------------------------------------------------------------------
    # Fixed Z limits
    # -------------------------------------------------------------------------

    camera_z_min = (
        z_center
        - camera_z_size / 2.0
    )

    camera_z_max = (
        z_center
        + camera_z_size / 2.0
    )

    print()
    print("Fixed camera field of view:")
    print(
        f"    X = "
        f"{camera_x_min:.3f} "
        f"-> "
        f"{camera_x_max:.3f} µm"
    )

    print(
        f"    Y = "
        f"{camera_y_min:.3f} "
        f"-> "
        f"{camera_y_max:.3f} µm"
    )

    print(
        f"    Z = "
        f"{camera_z_min:.3f} "
        f"-> "
        f"{camera_z_max:.3f} µm"
    )

    # =========================================================================
    # CHECK ALL TIMEPOINT DIMENSIONS
    # =========================================================================

    print()
    print(
        "Checking timepoint dimensions..."
    )

    for tp, tif_path in timepoint_files:

        volume = load_binary_segmentation(
            tif_path
        )

        if volume.shape != reference_shape:

            raise ValueError(
                "\nTimepoints do not have identical dimensions.\n\n"
                f"Reference t{first_tp:02d}: "
                f"{reference_shape}\n"
                f"t{tp:02d}: "
                f"{volume.shape}\n\n"
                "A fixed camera requires all timepoints "
                "to use the same volume dimensions."
            )

    print(
        "    All timepoints have identical dimensions."
    )

    # =========================================================================
    # GENERATE SURFACES
    # =========================================================================

    print()
    print("=" * 80)
    print("GENERATING 3D SURFACES")
    print("=" * 80)

    surfaces = []

    for index, (tp, tif_path) in enumerate(
        timepoint_files
    ):

        print()
        print(
            f"[{index + 1}/{len(timepoint_files)}] "
            f"Processing t{tp:02d}"
        )

        binary = load_binary_segmentation(
            tif_path
        )

        verts_xyz, faces = make_surface(
            binary
        )

        if verts_xyz is None:

            warnings.warn(
                f"t{tp:02d} contains no foreground."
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

    # =========================================================================
    # CREATE FIGURE
    # =========================================================================

    print()
    print("=" * 80)
    print("CREATING FIXED XZ CAMERA")
    print("=" * 80)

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
    # ORTHOGRAPHIC PROJECTION
    # =========================================================================
    #
    # Orthographic projection removes perspective.
    #
    # This makes the scale consistent across depth.
    #
    # =========================================================================

    ax.set_proj_type(
        "ortho"
    )

    # =========================================================================
    # FIXED CAMERA LIMITS
    # =========================================================================

    ax.set_xlim(
        camera_x_min,
        camera_x_max
    )

    ax.set_ylim(
        camera_y_min,
        camera_y_max
    )

    ax.set_zlim(
        camera_z_min,
        camera_z_max
    )

    # =========================================================================
    # PHYSICAL ASPECT RATIO
    # =========================================================================

    ax.set_box_aspect(
        (
            camera_x_size,
            camera_y_size,
            camera_z_size
        )
    )

    # =========================================================================
    # XZ CAMERA
    # =========================================================================
    #
    # Camera looks along Y.
    #
    # Screen:
    #
    #       X = horizontal
    #       Z = vertical
    #
    # =========================================================================

    ax.view_init(
        elev=0,
        azim=-90
    )

    # =========================================================================
    # COMPLETELY REMOVE AXES / BOUNDS / GRID
    # =========================================================================

    ax.set_axis_off()

    # =========================================================================
    # INITIAL SURFACE
    # =========================================================================

    current_surface = None

    first_surface = surfaces[0]

    if (
        first_surface["verts"] is not None
        and first_surface["faces"] is not None
    ):

        current_surface = ax.plot_trisurf(
            first_surface["verts"][:, 0],
            first_surface["verts"][:, 1],
            first_surface["verts"][:, 2],
            triangles=first_surface["faces"],
            color=SURFACE_COLOR,
            alpha=SURFACE_ALPHA,
            linewidth=0,
            antialiased=True,
        )

    # =========================================================================
    # NO TITLE
    # =========================================================================

    ax.set_title("")

    # =========================================================================
    # UPDATE FUNCTION
    # =========================================================================

    def update(frame_index):

        nonlocal current_surface

        data = surfaces[
            frame_index
        ]

        # ---------------------------------------------------------------------
        # REMOVE PREVIOUS SURFACE
        # ---------------------------------------------------------------------

        if current_surface is not None:

            current_surface.remove()

            current_surface = None

        # ---------------------------------------------------------------------
        # DRAW CURRENT SURFACE
        # ---------------------------------------------------------------------

        verts = data["verts"]
        faces = data["faces"]

        if (
            verts is not None
            and faces is not None
        ):

            current_surface = ax.plot_trisurf(
                verts[:, 0],
                verts[:, 1],
                verts[:, 2],
                triangles=faces,
                color=SURFACE_COLOR,
                alpha=SURFACE_ALPHA,
                linewidth=0,
                antialiased=True,
            )

        # ---------------------------------------------------------------------
        # REAPPLY FIXED CAMERA LIMITS
        #
        # These NEVER depend on the current cell.
        # ---------------------------------------------------------------------

        ax.set_xlim(
            camera_x_min,
            camera_x_max
        )

        ax.set_ylim(
            camera_y_min,
            camera_y_max
        )

        ax.set_zlim(
            camera_z_min,
            camera_z_max
        )

        # ---------------------------------------------------------------------
        # REAPPLY FIXED ASPECT
        # ---------------------------------------------------------------------

        ax.set_box_aspect(
            (
                camera_x_size,
                camera_y_size,
                camera_z_size
            )
        )

        # ---------------------------------------------------------------------
        # REAPPLY FIXED CAMERA
        # ---------------------------------------------------------------------

        ax.view_init(
            elev=0,
            azim=-90
        )

        # ---------------------------------------------------------------------
        # KEEP ALL AXES INVISIBLE
        # ---------------------------------------------------------------------

        ax.set_axis_off()

        if current_surface is not None:

            return [
                current_surface
            ]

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
        print(
            "Saving PNG frames..."
        )

        for frame_index, data in enumerate(
            surfaces
        ):

            update(
                frame_index
            )

            png_path = (
                OUTPUT_FOLDER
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
        OUTPUT_FOLDER
        / "fixed_camera_xz_motion.mp4"
    )

    print()
    print(
        "Saving MP4..."
    )

    print()
    print(
        f"    {output_mp4}"
    )

    writer = FFMpegWriter(
        fps=FPS,
        metadata={
            "title":
                "Fixed Camera XZ Segmentation Motion",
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

    # =========================================================================
    # CLOSE FIGURE
    # =========================================================================

    plt.close(
        fig
    )

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print()
    print("Input:")
    print(
        f"    {INPUT_CHANNEL_FOLDER}"
    )

    print()
    print("Timepoints:")
    print(
        f"    t{timepoint_files[0][0]:02d}"
        f" -> "
        f"t{timepoint_files[-1][0]:02d}"
    )

    print()
    print("VIEW:")
    print(
        "    Horizontal = X"
    )
    print(
        "    Vertical   = Z"
    )
    print(
        "    Depth      = Y"
    )

    print()
    print("CAMERA:")
    print(
        "    Fixed"
    )
    print(
        "    No recentering"
    )
    print(
        "    Looking along Y"
    )
    print(
        "    Orthographic"
    )

    print()
    print(
        f"ZOOM: {CAMERA_ZOOM:.2f}x"
    )

    print()
    print("AXES / BOUNDS:")
    print(
        "    Completely hidden"
    )

    print()
    print("MP4:")
    print(
        f"    {output_mp4}"
    )

    if SAVE_PNG_FRAMES:

        print()
        print("PNG frames:")
        print(
            f"    {OUTPUT_FOLDER}"
        )

    print()
    print("=" * 80)


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":

    main()