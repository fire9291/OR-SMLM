"""Provide Fresnel phase conversion, diffraction simulation, and Gaussian bead generation."""

from scipy.signal import fftconvolve as conv2d
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from skimage import io
import numpy as np
import cv2
import os
from skimage.util import random_noise
from units import *
from scipy.optimize import curve_fit

GAUSSIAN=1
PARABOLA=2

def gaussian(x, a, c, sigma, offset):
    return a * np.exp(-np.power(x - c, 2.) / (2 * np.power(sigma, 2.))) + offset

def grayPhaseCovert(img, bak=5.8, scale=4, fwhm=48 * um, pixel_size=6.5 * um, f=3 * mm, lamda=488 * nm):
    k = 2 * np.pi / lamda
    fwhm = fwhm * scale
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    img = (img - bak)
    img[img < 0] = 0
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    img = img - img.min()
    img = img / img.max()
    img = img + (img == 0) * np.spacing(0.001)

    img_par = (k / 2 / f) * (2 * np.power(sigma, 2) * np.log(img) + np.power(fwhm, 2))
    img_pahse = img_par * (img_par > 0)
    img_fresnel = np.mod(img_pahse, np.pi*2)
    return img_fresnel  

def binaryPhaseConvert(img, bak=5.8, scale=4, fwhm=48 * um, pixel_size=6.5 * um, f=3 * mm, lamda=488 * nm):
    k = 2 * np.pi / lamda
    fwhm = fwhm * scale
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    img = (img - bak)
    img[img < 0] = 0
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    img = img - img.min()
    img = img / img.max()
    img = img + (img == 0) * np.spacing(0.001)

    img_par = (k / 2 / f) * (2 * np.power(sigma, 2) * np.log(img) + np.power(fwhm, 2))
    img_pahse = img_par * (img_par > 0)
    a = np.floor_divide(img_pahse, np.pi).astype(int)
    img_fresnel = np.bitwise_and(a, np.ones(a.shape, dtype=int)) * np.pi
    return img_fresnel  

def startDiffraction(img_frenel, diffraction_scale=4, pixel_size=6.5 * um,
                     f=3 * mm, lamda=488 * nm, d=None):
    """Propagate a Fresnel phase image using the angular spectrum method.

    img_frenel is a 2D real phase image in radians, as produced by
    grayPhaseCovert or binaryPhaseConvert. diffraction_scale is the
    nearest-neighbor upsampling factor, and pixel_size is the input pixel
    spacing. f is the lens focal length, d is the propagation distance
    (defaulting to f), and lamda is the illumination wavelength. All four
    lengths are in meters.

    Return an upsampled uint8 intensity image normalized to a maximum of 255,
    matching Diff.diffration's intensity. Do not display or save the image.
    """
    phase = np.asarray(img_frenel)
    if phase.ndim != 2 or phase.size == 0 or np.iscomplexobj(phase):
        raise ValueError('img_frenel must be a nonempty two-dimensional real phase image')
    try:
        phase = np.asarray(phase, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('img_frenel must contain real numeric values') from exc
    if not np.all(np.isfinite(phase)):
        raise ValueError('img_frenel must contain only finite values')
    if (isinstance(diffraction_scale, (bool, np.bool_)) or
            not isinstance(diffraction_scale, (int, np.integer)) or diffraction_scale < 1):
        raise ValueError('diffraction_scale must be a positive integer')
    for name, value in (('pixel_size', pixel_size), ('f', f), ('lamda', lamda)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and greater than zero')
    if d is None:
        d = f
    if not np.isfinite(d):
        raise ValueError('d must be finite')

    simulation = Diff(input_field=phase, sample_rate=diffraction_scale,
                      pixel_size=pixel_size, f=f, mod_style='phase')
    simulation.lamda = lamda
    simulation.diffration(d=d)
    return simulation.intensity

class Diff:

    def __init__(self, r=128, c=128, f=3 * mm, pixel_size=6.5 * um, sample_rate=32,
                 input_field=None, random=True, beads_num=3, fluctuation=False,
                 flu_range=(0.5, 1), path='WF_1.tif', psf=GAUSSIAN, fwhm=48 * um, mag=1, fresnel=None,
                 mod_style='phase',
                 calculate_resolution=False):
        self.calculate_rs = calculate_resolution
        self.mag = mag  # magnitude default 200X
        self.lamda = 488 * nm
        self.f = f
        self.k = 2 * np.pi / self.lamda
        self.num = beads_num
        self.input_field = input_field  # Generate a pattern if none is provided.
        self.random = random
        self.fluctuation = fluctuation
        self.flu_range = flu_range
        self.path = path
        self.pixel_size = pixel_size
        self.scale = sample_rate
        self.psf = psf
        self.fwhm = fwhm * self.mag
        self.fwhm_pixel = fwhm / self.pixel_size # fwhm in pixel unit
        self.a = -1 / (self.fwhm * self.fwhm)
        self.sigma = self.fwhm / (2 * np.sqrt(2 * np.log(2)))
        self.sigma_pixel = self.sigma / pixel_size
        if self.input_field is None:
            self.r_raw = r
            self.c_raw = c

            self.img = np.zeros((self.r_raw, self.c_raw))
            if self.random:
                beads_r = np.random.randint(self.r_raw / 5, 4 * self.r_raw / 5, self.num)
                beads_c = np.random.randint(self.c_raw / 5, 4 * self.c_raw / 5, self.num)
                m = np.linspace(self.flu_range[0], self.flu_range[1], self.num) if self.fluctuation else np.ones(
                    self.num)  # Intensities vary over flu_range or remain at 1.
                for bc, br, intensity in zip(beads_c, beads_r, m):
                    self.img[br, bc] = intensity
            else:
                if self.num > 1:  # Place a regular grid within the central half of the image.
                    y = np.linspace(self.r_raw / 4, 3 * self.r_raw / 4, self.num)
                    print('y interval is {} pixel'.format(y[1]-y[0]))
                    x = np.linspace(self.c_raw / 4, 3 * self.c_raw / 4, self.num)
                    print('x interval is {} pixel'.format(x[1] - x[0]))
                else:  # Place one point at the image center.
                    y = 0.5 * self.r_raw
                    x = 0.5 * self.c_raw
                X, Y = np.meshgrid(x, y)
                m = np.linspace(self.flu_range[0], self.flu_range[1],
                                self.num * self.num) if self.fluctuation else np.ones(
                    self.num * self.num)  # Intensities vary over flu_range or remain at 1.
                # m = np.linspace(self.flu_range[0], self.flu_range[1], X.size)
                for br, bc, intensity in zip(Y.flatten(), X.flatten(), m):
                    self.img[int(br), int(bc)] = intensity

            if self.psf == GAUSSIAN:
                # Apply a Gaussian filter to simulate the point spread function.
                img_gau = gaussian_filter(self.img, sigma=self.sigma_pixel)

                # img_mag = cv2.resize(img_gau, None, fx=self.mag, fy=self.mag, interpolation=cv2.INTER_NEAREST)
                # h, w = img_gau.shape
                # H, W = img_mag.shape
                # r0, r1, c0, c1 = int(H/2-h/2), int(H/2+h/2), int(W/2-w/2), int(W/2+w/2),
                # img_gau = img_mag[r0:r1, c0:c1]

                img_gau = img_gau / img_gau.max()
                self.img_gau = img_gau
                self.img_conv = img_gau * np.pi * 2

            elif self.psf == PARABOLA:
                # Methods equation S3 uses FWHM as the aperture radius.
                # Avoid log(0) and clip negative phase after adding the aperture term.
                # img_par = -2 * self.a * np.power(self.sigma, 2) * np.log(img_gau) + 1
                # img_par[img_par == float('-inf')] = 0.0   
                img_gau = gaussian_filter(self.img, sigma=self.sigma_pixel)
                img_gau = img_gau + (img_gau == 0) * np.spacing(0.001)

                # img_mag = cv2.resize(img_gau, None, fx=self.mag, fy=self.mag, interpolation=cv2.INTER_LINEAR)
                # h, w = img_gau.shape
                # H, W = img_mag.shape
                # r0, r1, c0, c1 = int(H / 2 - h / 2), int(H / 2 + h / 2), int(W / 2 - w / 2), int(W / 2 + w / 2),
                # img_gau = img_mag[r0:r1, c0:c1]

                img_gau = img_gau / img_gau.max()
                self.img_gau = img_gau
                # img_par = -2 * self.a * np.power(self.sigma, 2) * np.log(img_gau) + 1
                img_par = (self.k / 2 / self.f) * (
                            2 * np.power(self.sigma, 2) * np.log(img_gau) + np.power(self.fwhm, 2))
                # img_par[img_par == float('-inf')] = 0.0
                self.img_conv = img_par * (img_par > 0)

            self.lx = self.c_raw * self.pixel_size
            self.ly = self.r_raw * self.pixel_size
            self.r_up = self.scale * self.r_raw
            self.c_up = self.scale * self.c_raw

            if fresnel == 'multi':  # Wrap the grayscale phase to [0, 2*pi).
                self.img_conv = np.mod(self.img_conv, 2 * np.pi)
            elif fresnel == 'binary':  # Alternate between 0 and pi for each pi interval.
                a = np.floor_divide(self.img_conv, np.pi).astype(int)
                self.img_conv = np.bitwise_and(a, np.ones(a.shape, dtype=int)) * np.pi

            self.img_upsample = cv2.resize(self.img_conv, None, fx=self.scale, fy=self.scale,
                                           interpolation=cv2.INTER_NEAREST)  # Preserve discrete phase values.
            if mod_style == 'intensity':
                self.img_lcos = self.img_upsample
            elif mod_style == 'phase':
                self.img_lcos = 1 * np.exp(1j * self.img_upsample)

        else:
            img_conv = self.input_field
            self.img_conv = img_conv
            self.r_raw = img_conv.shape[0]
            self.c_raw = img_conv.shape[1]

            self.lx = self.c_raw * self.pixel_size
            self.ly = self.r_raw * self.pixel_size
            self.r_up = self.scale * self.r_raw
            self.c_up = self.scale * self.c_raw

            # Use nearest-neighbor upsampling to preserve discrete phase values.
            self.img_upsample = cv2.resize(self.img_conv, None, fx=self.scale, fy=self.scale,
                                           interpolation=cv2.INTER_NEAREST)
            # self.img_upsample = self.img_upsample / self.img_upsample.max()
            if mod_style == 'intensity':
                self.img_lcos = self.img_upsample
            elif mod_style == 'phase':
                self.img_lcos = 1 * np.exp(1j * self.img_upsample)

    def gaufit(self, xdata, ydata):
        """Fit a 1D Gaussian and return predictions and 2.35 * |sigma|.

        The FWHM uses the same units as xdata. curve_fit raises on failure.
        """
        xdata = np.array(xdata)
        ydata = np.array(ydata)

        ini_a = ydata.max()
        ini_c = 0
        ini_sigma = 20
        ini_offset = ydata.min()
        popt, pcov = curve_fit(gaussian, xdata, ydata, p0=[ini_a, ini_c, ini_sigma, ini_offset])
        y_predict = gaussian(xdata, *popt)
        fwhm = np.abs(popt[2] * 2.35)
        return y_predict, fwhm

    def diffration(self, d=200 * um, show=False, save=False):
        """Propagate the input field and calculate normalized intensity.

        d is the propagation distance in meters. If show is True, plot the
        results and fit a profile through the brightest point. If save is
        True, write diffraction.tif and raw_conv.tif to the current directory.
        Results are stored on the instance; this method returns no image.
        Frequency components with a negative transfer-function square-root
        argument are set to zero rather than modeled as evanescent waves.
        Profile fitting can fail near image edges if the slice is too short.
        """
        lamda = self.lamda
        d = d
        k = 2 * np.pi / lamda
        x0 = np.linspace(-0.5 * self.lx, 0.5 * self.lx, self.c_up)
        y0 = np.linspace(-0.5 * self.ly, 0.5 * self.ly, self.r_up)
        kx = np.linspace(-0.5 / self.lx, 0.5 / self.lx, self.c_up) * self.c_up
        ky = np.linspace(-0.5 / self.ly, 0.5 / self.ly, self.r_up) * self.r_up
        kx, ky = np.meshgrid(kx, ky)

        # kx and ky are spatial frequencies (cycles/m); H is the transfer function.
        H = np.exp(1j * k * d * np.sqrt(1 - np.power(lamda * kx, 2) - np.power(lamda * ky, 2)))
        H[np.isnan(H)] = 0.0
        fa = np.fft.fftshift(np.fft.fft2(self.img_lcos))
        Fuf = fa * H
        U = np.fft.ifft2(Fuf)
        I = np.abs(U * U.conjugate())
        I_dwon = cv2.resize(I, None, fx=1 / self.scale, fy=1 / self.scale)
        I_dwon = I_dwon / np.max(I_dwon) * 255
        I = I / np.max(I) * 255

        self.field = U
        self.intensity = I.astype(np.uint8)
        if self.calculate_rs:
            rp1, cp1 = np.unravel_index(self.intensity.argmax(), self.intensity.shape)
            lenx = int(1.5 * self.fwhm_pixel * self.mag)
            lenx = lenx * self.scale
            y = self.intensity[rp1 - lenx: rp1 + lenx + 1, cp1]
            x = np.arange(-lenx, lenx + 1) * self.pixel_size / self.scale * 1e6
            y_gredict, self.resolution = self.gaufit(x, y)
        if show:
            fig, axes = plt.subplots(2, 2)
            ax = np.ravel(axes)
            ax[0].imshow(self.img_conv)
            ax[0].set_title('Phase on SLM')
            ax[1].imshow(abs(I))
            ax[1].set_title('Intensity after diffraction')

            # plot profile on LCOS
            rp0, cp0 = self.img_conv.shape
            rp0, cp0 = int(0.5 * rp0), int(0.5 * cp0)
            lenx = int(2 * self.fwhm_pixel * self.mag)
            y = self.img_conv[rp0 - lenx: rp0 + lenx + 1, cp0]
            x = np.arange(-lenx, lenx + 1) * self.pixel_size * 1e6
            # y_gau = self.img_gau[rp0 - lenx: rp0 + lenx + 1, cp0]
            # y_gredict, fwhm_predict = self.gaufit(x, y_gau)
            ax[2].set_title('FWHM_initial=48um; FWHM_magnitude = %.1fum' % (self.fwhm / um))
            ax[2].plot(x, y)
            # ax[2].plot(x, y_gau)
            ax[2].set_xlabel('um')
            ax[2].set_ylabel('phase')
            ax[2].grid()
            # plot profile after diffraction
            rp1, cp1 = np.unravel_index(self.intensity.argmax(), self.intensity.shape)
            lenx = lenx * self.scale
            y = self.intensity[rp1 - lenx: rp1 + lenx + 1, cp1]
            x = np.arange(-lenx, lenx + 1) * self.pixel_size / self.scale * 1e6
            y_gredict, fwhm_predict = self.gaufit(x, y)
            ax[3].set_title('d = %dum; FWHM = %.1fum' % (d * 1e6, fwhm_predict))
            ax[3].plot(x, y)
            ax[3].plot(x, y_gredict)
            ax[3].set_xlabel('um')
            ax[3].set_ylabel('intensity')
            ax[3].grid()
            ax[3].legend()
            plt.show()
        if save:
            io.imsave(os.path.join('diffraction.tif'), I.astype(np.uint8))
            io.imsave(os.path.join('raw_conv.tif'), self.img_conv.astype(np.uint8))

class GaussianBeads:
    """Generate a 2D Gaussian bead image with known ground-truth coordinates.

    Parameters
    ----------
    pattern : {'single', 'horizontal', 'triangle', 'cross'}
        A single point, horizontal pair, equilateral triangle, or center point
        with four surrounding points.
    fwhm, pixel_size : float
        Bead FWHM and pixel spacing in meters, defaulting to 40 um and 6.5 um.
    spacing : float
        Distance in FWHM units: between the horizontal pair, along a triangle
        edge, or from the cross center to an outer point. Ignored for a single.
    flu_range : tuple of float
        Uniform sampling range for bead peak intensities; (1, 1) by default.
        The sum of continuous Gaussians is normalized by its sampled maximum.
    baseline : float
        Constant background added to the normalized, noise-free image.
    noise_std : float
        Standard deviation of additive zero-mean Gaussian noise relative to
        normalized intensity. Defaults to zero; no clipping or renormalization
        is performed after adding noise.
    seed : int or None
        Random seed for reproducible bead intensities and noise.

    Attributes
    ----------
    pattern : str
        Selected arrangement.
    shape : tuple of int
        Image shape as (rows, columns).
    coordinates : numpy.ndarray
        Ground-truth (row, column) coordinates in pixels, shaped (beads, 2).
        Coordinates can be fractional and are not rounded to image samples.
    coordinates_xy : numpy.ndarray
        (x, y) coordinates in meters from the upper-left pixel center.
    intensities : numpy.ndarray
        Sampled peak intensity of each Gaussian before normalization.
    clean_image : numpy.ndarray
        Noise-free, background-free sum normalized to a sampled maximum of 1.
    image : numpy.ndarray
        clean_image with baseline and noise added; its maximum need not be 1.

    Each image edge is at least 2 FWHM from the nearest outer bead center.
    """

    def __init__(self, pattern='single', fwhm=40 * um, pixel_size=6.5 * um,
                 spacing=1.0, flu_range=(1.0, 1.0), baseline=0.0,
                 noise_std=0.0, seed=None):
        if pattern not in ('single', 'horizontal', 'triangle', 'cross'):
            raise ValueError("pattern must be 'single', 'horizontal', 'triangle', or 'cross'")
        for name, value in (('fwhm', fwhm), ('pixel_size', pixel_size),
                            ('spacing', spacing)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and greater than zero')
        if not np.isfinite(baseline) or baseline < 0:
            raise ValueError('baseline must be finite and nonnegative')
        if not np.isfinite(noise_std) or noise_std < 0:
            raise ValueError('noise_std must be finite and nonnegative')
        if len(flu_range) != 2:
            raise ValueError('flu_range must contain a minimum and a maximum')
        low, high = flu_range
        if not np.isfinite(low) or not np.isfinite(high) or low < 0 or low > high or high <= 0:
            raise ValueError('flu_range must satisfy 0 <= minimum <= maximum and maximum > 0')

        self.pattern = pattern
        self.fwhm = fwhm
        self.pixel_size = pixel_size
        self.spacing = spacing
        self.flu_range = (low, high)
        self.baseline = baseline
        self.noise_std = noise_std

        distance = spacing * fwhm
        if pattern == 'single':
            offsets_xy = np.array([[0.0, 0.0]])
        elif pattern == 'horizontal':
            offsets_xy = np.array([[-distance / 2, 0.0], [distance / 2, 0.0]])
        elif pattern == 'triangle':
            height = np.sqrt(3) * distance / 2
            offsets_xy = np.array([[0.0, -2 * height / 3],
                                   [-distance / 2, height / 3],
                                   [distance / 2, height / 3]])
        else:
            offsets_xy = np.array([[0.0, 0.0], [0.0, -distance],
                                   [distance, 0.0], [0.0, distance],
                                   [-distance, 0.0]]) # square pattern

        half_size_xy = np.ceil((np.max(np.abs(offsets_xy), axis=0) +
                                2 * fwhm) / pixel_size).astype(int)
        self.shape = (2 * half_size_xy[1] + 1, 2 * half_size_xy[0] + 1)
        self.coordinates_xy = offsets_xy + half_size_xy * pixel_size
        self.coordinates = (self.coordinates_xy / pixel_size)[:, ::-1]

        rng = np.random.default_rng(seed)
        self.intensities = rng.uniform(low, high, size=len(offsets_xy))
        sigma_pixels = fwhm / (2 * np.sqrt(2 * np.log(2)) * pixel_size)
        rows, cols = np.ogrid[:self.shape[0], :self.shape[1]]
        image = np.zeros(self.shape, dtype=float)
        for (row, col), intensity in zip(self.coordinates, self.intensities):
            image += intensity * np.exp(-((rows - row) ** 2 + (cols - col) ** 2) /
                                        (2 * sigma_pixels ** 2))
        peak = image.max()
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError('sampled bead image has no finite positive intensity')
        self.clean_image = image / peak
        self.image = self.clean_image + baseline
        if noise_std > 0:
            self.image = self.image + rng.normal(0.0, noise_std, self.shape)

    def show(self, mark_centers=True, ax=None):
        """Show the image and optional ground-truth centers; return (figure, axes)."""
        if ax is None:
            _, ax = plt.subplots()
        ax.imshow(self.image, cmap='gray', origin='upper')
        if mark_centers:
            ax.scatter(self.coordinates[:, 1], self.coordinates[:, 0],
                       marker='+', color='red', label='Bead centers')
            ax.legend()
        ax.set_xlabel('Column (pixel)')
        ax.set_ylabel('Row (pixel)')
        ax.set_title(f'Gaussian beads: {self.pattern}')
        return ax.figure, ax

if __name__ == '__main__':
    pass
