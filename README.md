# OR-SMLM
Python code and representative data for optical reconstruction single-molecule localization microscopy (OR-SMLM), including phase mapping, Fresnel lens pattern generation, and SLM encoding for LCoS and FLCoS devices.
This project converts fluorescence image stacks into Fresnel patterns and
simulates diffraction of phase patterns using the angular spectrum method.
It includes grayscale and binary pattern conversion scripts and a simulation
example using a synthetic Gaussian bead.

## Requirements

- Python 3.14.4 (the version used to test the listed dependencies)
- The Python packages in `requirements.txt`
- Tkinter and a graphical desktop for interactive image windows. Tkinter is
  included with many Python installations; on some Linux distributions it
  must be installed separately through the system package manager.

## Installation

Download or clone this repository, then open a terminal in its root directory.
For example, on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "from pathlib import Path; Path('output').mkdir(exist_ok=True)"
```

The last command creates the output directory if it is missing. To check that
Tkinter is available, run `python -c "import tkinter"`.

## Convert an image stack

Run the scripts from the repository root so their relative paths resolve
correctly. Each script reads a grayscale TIFF stack with shape
`(frames, rows, columns)` and writes PNG files into `output`.

```powershell
python grayscale_phase_convert.py
python binary_phase_convert.py
```

The default input files are `data/microtube2D 1-10.tif` for grayscale
conversion and `data/Line_1-10.tif` for binary conversion. To use your own
data, edit `file_path` and `dir_out` near the top of the relevant script.
Ensure the output directory already exists. The scripts do not accept
command-line arguments.

Adjust the parameters in the script for your experiment:

- `scale`: input image upsampling factor.
- `pixel_size`, `f`, and `lamda`: pixel size, focal length, and wavelength.
  The constants in `units.py` express these lengths in meters.
- `fwhm_p`: FWHM in pixels measured from the original image.
- `bak` and `th`: background intensity and minimum frame maximum. Frames
  with a maximum below `th` are skipped.
- `r_out` and `c_out`: binary output dimensions; the binary pattern is
  centered or cropped to this size. The grayscale script currently saves
  the resized phase pattern without applying these dimensions.

The grayscale script saves `grayscale_phase_1.png`, etc., and displays the
last processed original image and wrapped phase in radians. Saved grayscale
PNGs are normalized to the maximum of each phase image, rather than a fixed
0-to-2-pi scale. The binary script saves `binary_phase_0.png`, etc., and
displays the original and a grayscale pattern view. Existing files with the
same names can be overwritten.

## Simulate diffraction

```powershell
python diffraction_simulation.py
```

This example generates a synthetic Gaussian bead, converts it to a Fresnel
phase pattern, and displays the bead, phase, and simulated diffraction
intensity. Edit its parameters to change the simulation.

## Project files

- `grayscale_phase_convert.py`: image-stack to grayscale phase conversion.
- `binary_phase_convert.py`: image-stack to binary pattern conversion.
- `diff.py`: conversion functions, diffraction simulation, and Gaussian bead
  generation.
- `diffraction_simulation.py`: standalone simulation example.
- `units.py`: SI-based unit constants.
- `data`: example input image stacks.
  
## Data

The data folder contains two representative datasets used in this study:

- 'microtube2D 1-00.tif': The first 10 frames of the raw dSTORM image sequence of cellular microtubules, corresponding to the experimental data shown in Fig. 3.
- 'Line_1-10.tif': Simulated single-molecule localization data representing a line structure, used to demonstrate binary phase conversion with the FLCoS and corresponding to Fig. 4.
