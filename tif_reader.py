import os
import re
from pathlib import Path

import numpy as np
import tifffile


# ============================================================
# USER INPUT
# ============================================================

# ------------------------------------------------------------
# CHANGE THIS TO YOUR INPUT FOLDER
# ------------------------------------------------------------

INPUT_FOLDER = Path(
    r"D:\3DTFM with Jacobelli\Hoechst, LA, and beads\10-14-26 nEW-02"
)


# ============================================================
# OUTPUT FOLDER
# ============================================================

# Example:
#
# INPUT:
#     C:\Data\LAGFP_experiment
#
# OUTPUT:
#     C:\Data\LAGFP_experiment_combined
#
# The original files are NOT modified.

OUTPUT_FOLDER = (
    INPUT_FOLDER.parent /
    f"{INPUT_FOLDER.name}_combined"
)


# ============================================================
# SETTINGS
# ============================================================

# Number of channels expected.
NUM_CHANNELS = 4

# If True, an existing c#_t##.tif will be overwritten.
OVERWRITE_EXISTING = True

# Check that all Z-slices belonging to the same
# channel/timepoint have matching calibration.
CHECK_METADATA_CONSISTENCY = True


# ============================================================
# CHECK INPUT FOLDER
# ============================================================

if not INPUT_FOLDER.exists():

    raise FileNotFoundError(
        "\nInput folder does not exist:\n"
        f"{INPUT_FOLDER}\n"
    )


if not INPUT_FOLDER.is_dir():

    raise NotADirectoryError(
        "\nInput path is not a folder:\n"
        f"{INPUT_FOLDER}\n"
    )


# ============================================================
# CREATE OUTPUT FOLDERS
# ============================================================

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


for channel in range(1, NUM_CHANNELS + 1):

    channel_folder = (
        OUTPUT_FOLDER /
        f"channel_{channel}"
    )

    channel_folder.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# FIND TIFF FILES
# ============================================================

tif_files = []

for file_path in INPUT_FOLDER.iterdir():

    if not file_path.is_file():
        continue

    if file_path.suffix.lower() not in [
        ".tif",
        ".tiff"
    ]:
        continue

    tif_files.append(file_path)


if len(tif_files) == 0:

    raise RuntimeError(
        "\nNo TIFF files were found in:\n"
        f"{INPUT_FOLDER}\n"
    )


# Sort for reproducibility.
tif_files = sorted(
    tif_files,
    key=lambda p: p.name.lower()
)


print()
print("=" * 80)
print("TIFF Z-STACK COMBINATION")
print("=" * 80)
print()

print("Input folder:")
print(f"  {INPUT_FOLDER}")

print()

print("Output folder:")
print(f"  {OUTPUT_FOLDER}")

print()

print(f"Found {len(tif_files)} TIFF files.")

print()


# ============================================================
# FILENAME PATTERN
# ============================================================

# Expected filename structure:
#
#     ..._t001_z001_c001.tif
#
#     ..._t001_z002_c001.tif
#
#     ..._t001_z003_c001.tif
#
# etc.
#
# The part before _t###_z###_c### does not matter.

filename_pattern = re.compile(
    r"_t(\d+)_z(\d+)_c(\d+)\.(?:tif|tiff)$",
    re.IGNORECASE
)


# ============================================================
# DATA STRUCTURE
# ============================================================

# Data will look like:
#
# data[channel][timepoint][z] = filename
#
# Example:
#
# data[1][1][1] =
#     "..._t001_z001_c001.tif"
#
# data[1][1][2] =
#     "..._t001_z002_c001.tif"

data = {}


unrecognized_files = []


# ============================================================
# PARSE FILENAMES
# ============================================================

for file_path in tif_files:

    match = filename_pattern.search(
        file_path.name
    )


    if match is None:

        unrecognized_files.append(
            file_path.name
        )

        continue


    timepoint = int(
        match.group(1)
    )

    z_slice = int(
        match.group(2)
    )

    channel = int(
        match.group(3)
    )


    # --------------------------------------------------------
    # Check channel number
    # --------------------------------------------------------

    if channel < 1 or channel > NUM_CHANNELS:

        print(
            "WARNING: Ignoring file with "
            f"unexpected channel {channel}:"
        )

        print(
            f"    {file_path.name}"
        )

        continue


    # --------------------------------------------------------
    # Create dictionary levels
    # --------------------------------------------------------

    if channel not in data:

        data[channel] = {}


    if timepoint not in data[channel]:

        data[channel][timepoint] = {}


    # --------------------------------------------------------
    # Detect duplicate Z slices
    # --------------------------------------------------------

    if z_slice in data[channel][timepoint]:

        previous_file = (
            data[channel][timepoint][z_slice]
        )


        raise RuntimeError(
            "\nDuplicate Z-slice detected!\n\n"

            f"Channel:   {channel}\n"
            f"Timepoint: {timepoint}\n"
            f"Z-slice:   {z_slice}\n\n"

            "First file:\n"
            f"  {previous_file}\n\n"

            "Second file:\n"
            f"  {file_path}\n"
        )


    # --------------------------------------------------------
    # Store file
    # --------------------------------------------------------

    data[channel][timepoint][z_slice] = (
        file_path
    )


# ============================================================
# REPORT UNRECOGNIZED FILES
# ============================================================

if len(unrecognized_files) > 0:

    print()
    print("-" * 80)
    print("WARNING: UNRECOGNIZED TIFF FILES")
    print("-" * 80)
    print()

    print(
        "These TIFF files did not match the expected pattern:"
    )

    print(
        "    *_t###_z###_c###.tif"
    )

    print()

    for filename in unrecognized_files:

        print(
            f"  {filename}"
        )

    print()


# ============================================================
# HELPER:
# GET TIFF RESOLUTION INFORMATION
# ============================================================

def get_resolution_information(
    file_path
):

    """
    Read X/Y TIFF resolution information.

    Returns:
        resolution:
            ((numerator, denominator),
             (numerator, denominator))

        resolution_unit:
            Original TIFF resolution unit.

    This preserves the original TIFF resolution rather
    than converting it to an approximate floating-point
    value.
    """

    with tifffile.TiffFile(
        file_path
    ) as tif:

        page = tif.pages[0]


        x_resolution = None
        y_resolution = None
        resolution_unit = None


        # ----------------------------------------------------
        # X resolution
        # ----------------------------------------------------

        if "XResolution" in page.tags:

            x_resolution = (
                page.tags[
                    "XResolution"
                ].value
            )


        # ----------------------------------------------------
        # Y resolution
        # ----------------------------------------------------

        if "YResolution" in page.tags:

            y_resolution = (
                page.tags[
                    "YResolution"
                ].value
            )


        # ----------------------------------------------------
        # Resolution unit
        # ----------------------------------------------------

        if "ResolutionUnit" in page.tags:

            resolution_unit = (
                page.tags[
                    "ResolutionUnit"
                ].value
            )


    if (
        x_resolution is None
        or
        y_resolution is None
    ):

        resolution = None

    else:

        resolution = (
            x_resolution,
            y_resolution
        )


    return (
        resolution,
        resolution_unit
    )


# ============================================================
# HELPER:
# READ IMAGEJ METADATA
# ============================================================

def get_imagej_metadata(
    file_path
):

    """
    Read ImageJ metadata from the first TIFF page.

    Returns:
        metadata dictionary or None
    """

    with tifffile.TiffFile(
        file_path
    ) as tif:

        imagej_metadata = (
            tif.imagej_metadata
        )


        if imagej_metadata is None:

            return None


        # Make an independent copy so that
        # modifying it does not modify tifffile's
        # internal object.

        metadata = dict(
            imagej_metadata
        )


    return metadata


# ============================================================
# HELPER:
# EXTRACT CALIBRATION INFORMATION
# ============================================================

def get_calibration(
    file_path
):

    """
    Extract the calibration information that is most
    relevant to ImageJ/Fiji.

    Returns a dictionary containing:

        unit
        spacing
        x_resolution
        y_resolution
        resolution_unit
    """

    metadata = get_imagej_metadata(
        file_path
    )


    resolution, resolution_unit = (
        get_resolution_information(
            file_path
        )
    )


    unit = None
    spacing = None


    if metadata is not None:

        unit = metadata.get(
            "unit",
            None
        )

        spacing = metadata.get(
            "spacing",
            None
        )


    return {
        "unit": unit,
        "spacing": spacing,
        "resolution": resolution,
        "resolution_unit": resolution_unit
    }


# ============================================================
# HELPER:
# COMPARE CALIBRATION
# ============================================================

def calibrations_match(
    calibration_a,
    calibration_b
):

    """
    Determine whether two calibration dictionaries
    match.
    """

    if calibration_a["unit"] != calibration_b["unit"]:

        return False


    if calibration_a["spacing"] != calibration_b["spacing"]:

        return False


    if calibration_a["resolution"] != calibration_b["resolution"]:

        return False


    if (
        calibration_a["resolution_unit"]
        !=
        calibration_b["resolution_unit"]
    ):

        return False


    return True


# ============================================================
# DATASET SUMMARY
# ============================================================

print()
print("=" * 80)
print("DATASET SUMMARY")
print("=" * 80)


for channel in sorted(data.keys()):

    timepoints = sorted(
        data[channel].keys()
    )


    print()
    print(
        f"CHANNEL {channel}"
    )

    print(
        f"  Number of timepoints: "
        f"{len(timepoints)}"
    )


    if len(timepoints) == 0:

        continue


    print(
        f"  Timepoint range: "
        f"t{timepoints[0]:02d} "
        f"-> "
        f"t{timepoints[-1]:02d}"
    )


    for timepoint in timepoints:

        z_slices = sorted(
            data[channel][timepoint].keys()
        )


        print(
            f"    t{timepoint:02d}: "
            f"{len(z_slices)} Z-slices "
            f"("
            f"z{z_slices[0]:03d}"
            f" -> "
            f"z{z_slices[-1]:03d}"
            f")"
        )


# ============================================================
# COMBINE STACKS
# ============================================================

print()
print("=" * 80)
print("COMBINING TIFF STACKS")
print("=" * 80)
print()


total_stacks = 0


# ============================================================
# LOOP THROUGH CHANNELS
# ============================================================

for channel in sorted(data.keys()):


    channel_folder = (
        OUTPUT_FOLDER /
        f"channel_{channel}"
    )


    # ========================================================
    # LOOP THROUGH TIMEPOINTS
    # ========================================================

    for timepoint in sorted(
        data[channel].keys()
    ):


        z_dictionary = (
            data[channel][timepoint]
        )


        # ----------------------------------------------------
        # Sort Z slices numerically
        # ----------------------------------------------------

        z_numbers = sorted(
            z_dictionary.keys()
        )


        # ----------------------------------------------------
        # Check missing Z slices
        # ----------------------------------------------------

        if len(z_numbers) > 1:

            expected_z = list(
                range(
                    z_numbers[0],
                    z_numbers[-1] + 1
                )
            )


            missing_z = sorted(
                set(expected_z)
                -
                set(z_numbers)
            )


            if len(missing_z) > 0:

                print()
                print(
                    "WARNING: Missing Z-slices"
                )

                print(
                    f"  Channel:   {channel}"
                )

                print(
                    f"  Timepoint: {timepoint}"
                )

                print(
                    f"  Missing:   "
                    f"{missing_z}"
                )

                print()


        # ----------------------------------------------------
        # List of files in Z order
        # ----------------------------------------------------

        ordered_files = [
            z_dictionary[z]
            for z in z_numbers
        ]


        # ====================================================
        # READ FIRST FILE
        # ====================================================

        first_file = ordered_files[0]


        print()
        print(
            "-" * 80
        )

        print(
            f"Channel {channel} | "
            f"Timepoint {timepoint:02d}"
        )

        print(
            "-" * 80
        )

        print(
            f"First source file:"
        )

        print(
            f"  {first_file.name}"
        )


        # ----------------------------------------------------
        # Read first image
        # ----------------------------------------------------

        first_image = (
            tifffile.imread(
                first_file
            )
        )


        first_image = np.asarray(
            first_image
        )


        # ----------------------------------------------------
        # We expect individual files to be 2D.
        #
        # If one source TIFF is already a 3D stack,
        # its pages are handled below.
        # ----------------------------------------------------

        if first_image.ndim == 2:

            expected_xy_shape = (
                first_image.shape
            )

            output_dtype = (
                first_image.dtype
            )

        elif first_image.ndim == 3:

            expected_xy_shape = (
                first_image.shape[1:]
            )

            output_dtype = (
                first_image.dtype
            )

        else:

            raise RuntimeError(
                "\nUnexpected image dimensions!\n"
                f"File: {first_file}\n"
                f"Shape: {first_image.shape}\n"
                f"Dimensions: {first_image.ndim}\n"
            )


        # ====================================================
        # GET ORIGINAL METADATA
        # ====================================================

        original_imagej_metadata = (
            get_imagej_metadata(
                first_file
            )
        )


        original_resolution, original_resolution_unit = (
            get_resolution_information(
                first_file
            )
        )


        first_calibration = (
            get_calibration(
                first_file
            )
        )


        # ====================================================
        # REPORT CALIBRATION
        # ====================================================

        print()
        print("Calibration detected:")


        if first_calibration["unit"] is not None:

            print(
                f"  ImageJ unit: "
                f"{first_calibration['unit']}"
            )

        else:

            print(
                "  ImageJ unit: "
                "not present"
            )


        if first_calibration["spacing"] is not None:

            print(
                f"  Z spacing: "
                f"{first_calibration['spacing']}"
            )

        else:

            print(
                "  Z spacing: "
                "not present"
            )


        if first_calibration["resolution"] is not None:

            print(
                f"  X/Y TIFF resolution: "
                f"{first_calibration['resolution']}"
            )

        else:

            print(
                "  X/Y TIFF resolution: "
                "not present"
            )


        if (
            first_calibration["resolution_unit"]
            is not None
        ):

            print(
                f"  TIFF resolution unit: "
                f"{first_calibration['resolution_unit']}"
            )


        # ====================================================
        # CHECK METADATA FOR ALL Z FILES
        # ====================================================

        if CHECK_METADATA_CONSISTENCY:

            print()
            print(
                "Checking metadata consistency..."
            )


            for current_file in ordered_files:

                current_calibration = (
                    get_calibration(
                        current_file
                    )
                )


                if not calibrations_match(
                    first_calibration,
                    current_calibration
                ):

                    raise RuntimeError(
                        "\n\nVoxel/TIFF calibration "
                        "mismatch detected!\n\n"

                        "The files being combined do not "
                        "all have identical calibration.\n\n"

                        f"Reference file:\n"
                        f"  {first_file}\n\n"

                        f"Problem file:\n"
                        f"  {current_file}\n\n"

                        f"Reference calibration:\n"
                        f"  {first_calibration}\n\n"

                        f"Problem calibration:\n"
                        f"  {current_calibration}\n\n"

                        "The script stopped rather than "
                        "silently creating a stack with "
                        "inconsistent voxel sizes."
                    )


            print(
                "  Metadata check: PASSED"
            )


        # ====================================================
        # READ ALL Z-SLICES
        # ====================================================

        slices = []


        print()
        print(
            f"Reading {len(ordered_files)} "
            f"Z-slices..."
        )


        for z_index, file_path in enumerate(
            ordered_files
        ):

            print(
                f"  Z {z_numbers[z_index]:03d}: "
                f"{file_path.name}"
            )


            image = tifffile.imread(
                file_path
            )


            image = np.asarray(
                image
            )


            # ------------------------------------------------
            # Normal 2D Z slice
            # ------------------------------------------------

            if image.ndim == 2:

                if image.shape != expected_xy_shape:

                    raise RuntimeError(
                        "\nXY dimensions do not match!\n\n"

                        f"Channel: {channel}\n"
                        f"Timepoint: {timepoint}\n"
                        f"File: {file_path}\n\n"

                        f"Expected: "
                        f"{expected_xy_shape}\n"

                        f"Found: "
                        f"{image.shape}\n"
                    )


                slices.append(
                    image
                )


            # ------------------------------------------------
            # Already 3D TIFF
            # ------------------------------------------------

            elif image.ndim == 3:

                if image.shape[1:] != expected_xy_shape:

                    raise RuntimeError(
                        "\nXY dimensions do not match!\n\n"

                        f"Channel: {channel}\n"
                        f"Timepoint: {timepoint}\n"
                        f"File: {file_path}\n\n"

                        f"Expected XY: "
                        f"{expected_xy_shape}\n"

                        f"Found XY: "
                        f"{image.shape[1:]}\n"
                    )


                for page in image:

                    slices.append(
                        page
                    )


            else:

                raise RuntimeError(
                    "\nUnsupported TIFF dimensions!\n\n"
                    f"File: {file_path}\n"
                    f"Shape: {image.shape}\n"
                )


        # ====================================================
        # COMBINE INTO 3D ARRAY
        # ====================================================

        combined_stack = np.stack(
            slices,
            axis=0
        )


        # ----------------------------------------------------
        # Confirm dtype
        # ----------------------------------------------------

        if combined_stack.dtype != output_dtype:

            print(
                "WARNING: dtype changed during "
                "combination."
            )

            print(
                f"  Original dtype: "
                f"{output_dtype}"
            )

            print(
                f"  Combined dtype: "
                f"{combined_stack.dtype}"
            )


        # ====================================================
        # PREPARE IMAGEJ METADATA
        # ====================================================

        if original_imagej_metadata is None:

            imagej_metadata = {}

        else:

            imagej_metadata = dict(
                original_imagej_metadata
            )


        # ----------------------------------------------------
        # Preserve the physical unit
        # ----------------------------------------------------

        if (
            first_calibration["unit"]
            is not None
        ):

            imagej_metadata["unit"] = (
                first_calibration["unit"]
            )


        # ----------------------------------------------------
        # Preserve Z spacing
        # ----------------------------------------------------

        if (
            first_calibration["spacing"]
            is not None
        ):

            imagej_metadata["spacing"] = (
                first_calibration["spacing"]
            )


        # ----------------------------------------------------
        # This output is a single 3D stack:
        #
        # C = 1
        # Z = number of combined slices
        # T = 1
        # ----------------------------------------------------

        imagej_metadata["channels"] = 1

        imagej_metadata["slices"] = (
            combined_stack.shape[0]
        )

        imagej_metadata["frames"] = 1

        imagej_metadata["hyperstack"] = True


        # ----------------------------------------------------
        # Tell ImageJ that the stack is Z-Y-X.
        # ----------------------------------------------------

        imagej_metadata["axes"] = "ZYX"


        # ====================================================
        # OUTPUT FILENAME
        # ====================================================

        output_filename = (
            f"c{channel}_t{timepoint:02d}.tif"
        )


        output_path = (
            channel_folder /
            output_filename
        )


        # ====================================================
        # EXISTING FILE
        # ====================================================

        if (
            output_path.exists()
            and
            not OVERWRITE_EXISTING
        ):

            print()
            print(
                f"SKIPPING existing file:"
            )

            print(
                f"  {output_path}"
            )

            continue


        # ====================================================
        # WRITE TIFF
        # ====================================================

        print()
        print(
            "Writing ImageJ-compatible TIFF..."
        )


        tifffile.imwrite(
            output_path,
            combined_stack,

            # ------------------------------------------------
            # Tell tifffile to create ImageJ-compatible
            # metadata.
            # ------------------------------------------------
            imagej=True,

            # ------------------------------------------------
            # Preserve original X/Y resolution.
            # ------------------------------------------------
            resolution=original_resolution,

            # ------------------------------------------------
            # Preserve original TIFF resolution unit.
            # ------------------------------------------------
            resolutionunit=original_resolution_unit,

            # ------------------------------------------------
            # Preserve ImageJ metadata.
            # ------------------------------------------------
            metadata=imagej_metadata,

            # ------------------------------------------------
            # Do not apply lossy compression.
            # ------------------------------------------------
            compression=None,

            # ------------------------------------------------
            # Let tifffile determine whether BigTIFF is
            # necessary for very large stacks.
            # ------------------------------------------------
            bigtiff=None
        )


        # ====================================================
        # VERIFY OUTPUT EXISTS
        # ====================================================

        if not output_path.exists():

            raise RuntimeError(
                "\nOutput TIFF was not created:\n"
                f"{output_path}\n"
            )


        # ====================================================
        # VERIFY OUTPUT METADATA
        # ====================================================

        print()
        print(
            "Verifying output TIFF..."
        )


        with tifffile.TiffFile(
            output_path
        ) as output_tif:

            output_imagej_metadata = (
                output_tif.imagej_metadata
            )


            output_shape = (
                output_tif.series[0].shape
            )


            output_dtype = (
                output_tif.series[0].dtype
            )


        print(
            f"  Output shape: "
            f"{output_shape}"
        )

        print(
            f"  Output dtype: "
            f"{output_dtype}"
        )


        # ----------------------------------------------------
        # Verify Z spacing
        # ----------------------------------------------------

        if (
            first_calibration["spacing"]
            is not None
        ):

            if output_imagej_metadata is None:

                raise RuntimeError(
                    "\nImageJ metadata was expected "
                    "but was not found in output:\n"
                    f"{output_path}\n"
                )


            output_spacing = (
                output_imagej_metadata.get(
                    "spacing",
                    None
                )
            )


            if output_spacing != (
                first_calibration["spacing"]
            ):

                raise RuntimeError(
                    "\nZ spacing was not preserved!\n\n"

                    f"Original: "
                    f"{first_calibration['spacing']}\n"

                    f"Output: "
                    f"{output_spacing}\n"
                )


        # ----------------------------------------------------
        # Verify physical unit
        # ----------------------------------------------------

        if (
            first_calibration["unit"]
            is not None
        ):

            output_unit = (
                output_imagej_metadata.get(
                    "unit",
                    None
                )
            )


            if output_unit != (
                first_calibration["unit"]
            ):

                raise RuntimeError(
                    "\nPhysical unit was not "
                    "preserved!\n\n"

                    f"Original: "
                    f"{first_calibration['unit']}\n"

                    f"Output: "
                    f"{output_unit}\n"
                )


        # ====================================================
        # FILE SIZE
        # ====================================================

        file_size_mb = (
            output_path.stat().st_size
            /
            (1024 ** 2)
        )


        # ====================================================
        # SUCCESS MESSAGE
        # ====================================================

        print()
        print(
            "SUCCESS:"
        )

        print(
            f"  {output_filename}"
        )

        print(
            f"  Shape: "
            f"{combined_stack.shape}"
        )

        print(
            f"  dtype: "
            f"{combined_stack.dtype}"
        )

        print(
            f"  File size: "
            f"{file_size_mb:.2f} MB"
        )


        if (
            first_calibration["unit"]
            is not None
        ):

            print(
                f"  Unit: "
                f"{first_calibration['unit']}"
            )


        if (
            first_calibration["spacing"]
            is not None
        ):

            print(
                f"  Z spacing: "
                f"{first_calibration['spacing']}"
            )


        print(
            f"  Saved to:"
        )

        print(
            f"    {output_path}"
        )


        total_stacks += 1


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print()
print("=" * 80)
print("SUCCESS")
print("=" * 80)
print()

print(
    f"Created {total_stacks} combined TIFF stacks."
)

print()

print(
    "Output folder:"
)

print(
    f"  {OUTPUT_FOLDER}"
)

print()


# ============================================================
# COUNT OUTPUTS BY CHANNEL
# ============================================================

for channel in range(
    1,
    NUM_CHANNELS + 1
):

    channel_folder = (
        OUTPUT_FOLDER /
        f"channel_{channel}"
    )


    output_files = sorted(
        channel_folder.glob(
            "*.tif"
        )
    )


    print(
        f"Channel {channel}: "
        f"{len(output_files)} timepoint files"
    )


# ============================================================
# EXAMPLE OUTPUT
# ============================================================

print()
print(
    "Example output files:"
)

print()

for channel in range(
    1,
    NUM_CHANNELS + 1
):

    print(
        f"  channel_{channel}\\"
        f"c{channel}_t01.tif"
    )


print()
print("=" * 80)
print("DONE")
print("=" * 80)
print()