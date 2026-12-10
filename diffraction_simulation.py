"""Simulate and display diffraction of a Fresnel phase pattern from a Gaussian bead."""

from diff import *

beads = GaussianBeads(pattern='single', fwhm=48 * um, pixel_size=6.5 * um,
                        spacing=3, flu_range=(1.0, 1.0), baseline=0.0,
                        noise_std=0.00, seed=42) # generate a single Gaussian emmiter with specified parameters
focal_length = 5 * mm
wavelength = 488 * nm
diffraction_scale = 2 # using for upsampling the diffraction image to avoid aliasing artifacts

# Convert the Gaussian bead image to a Fresnel phase pattern
phase_pattern = grayPhaseCovert(
    beads.image, bak=beads.baseline*1.0, scale=4, fwhm=beads.fwhm,
    pixel_size=beads.pixel_size, f=focal_length, lamda=wavelength,
)
diffraction_image = startDiffraction(
    phase_pattern, diffraction_scale=diffraction_scale,
    pixel_size=beads.pixel_size, f=focal_length, lamda=wavelength,
    d=focal_length,
) # simulate the diffraction pattern of the Fresnel phase pattern using the specified parameters

fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
beads.show(ax=axes[0])
phase_plot = axes[1].imshow(phase_pattern, cmap='twilight', vmin=0, vmax=2 * np.pi)
axes[1].set_title('Fresnel phase pattern')
axes[1].set_xlabel('Column (pixel)')
axes[1].set_ylabel('Row (pixel)')
fig.colorbar(phase_plot, ax=axes[1], label='Phase (rad)')
diffraction_plot = axes[2].imshow(diffraction_image, cmap='gray', vmin=0, vmax=255)
axes[2].set_title('Diffraction intensity')
axes[2].set_xlabel('Column (upsampled pixel)')
axes[2].set_ylabel('Row (upsampled pixel)')
fig.colorbar(diffraction_plot, ax=axes[2], label='Intensity (0–255)')
plt.show()
