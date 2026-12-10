"""Convert an image stack into binary Fresnel patterns and display the last result."""

from scipy.signal import fftconvolve as conv2d
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from skimage import io
import numpy as np
import cv2
import os
from skimage.util import random_noise
from diff import *
from units import *
from scipy.optimize import curve_fit
from tqdm import tqdm
import tkinter.filedialog
import sys

def image_aligne(img_out, img_scale):
    r_out, c_out = img_out.shape
    r_scale, c_scale = img_scale.shape
    if (r_out <= r_scale) & (c_out <= c_scale):
        r_start = int(r_scale / 2 - r_out / 2)
        r_end = int(r_scale / 2 + r_out / 2)
        c_start = int(c_scale / 2 - c_out / 2)
        c_end = int(c_scale / 2 + c_out / 2)
        img_out = img_scale[r_start:r_end, c_start:c_end]

    elif (r_out > r_scale) & (c_out > c_scale):
        r_start = int(r_out / 2 - r_scale / 2)
        r_end = int(r_out / 2 + r_scale / 2)
        c_start = int(c_out / 2 - c_scale / 2)
        c_end = int(c_out / 2 + c_scale / 2)
        img_out[r_start:r_end, c_start:c_end] = img_scale

    elif (r_out <= r_scale) & (c_out > c_scale):
        r_start = int(r_scale / 2 - r_out / 2)
        r_end = int(r_scale / 2 + r_out / 2)
        c_start = int(c_out / 2 - c_scale / 2)
        c_end = int(c_out / 2 + c_scale / 2)
        img_out[:, c_start:c_end] = img_scale[r_start:r_end, :]

    elif (r_out > r_scale) & (c_out <= c_scale):
        r_start = int(r_out / 2 - r_scale / 2)
        r_end = int(r_out / 2 + r_scale / 2)
        c_start = int(c_scale / 2 - c_out / 2)
        c_end = int(c_scale / 2 + c_out / 2)
        img_out[r_start:r_end, :] = img_scale[:, c_start:c_end]

    return img_out


root = tkinter.Tk()
root.withdraw()

file_path = 'data/Line_1-10.tif'  # input image stack
dir_out = 'output/'  # output directory
scale = 5  # upsampling factor
pixel_size = 13.62 * um  # pixel size in micrometers
f = 5 * mm  # focal length of the lens in millimeters
lamda = 488 * nm  # wavelength of the light in nanometers
k = 2 * np.pi / lamda  # wave number
r_out = 1024  # output image height in pixels
c_out = 1280  # output image width in pixels
fwhm_p = 3.0  # FWHM in pixel unit, measured from the original image

fwhm = fwhm_p * pixel_size * scale  # FWHM in length units
sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))  # Gaussian standard deviation

bak = 220  # background intensity
th = 400  # intensity threshold for filtering out low-intensity images
images = io.imread(file_path)

_, r_ini, c_ini = images.shape
r_scale, c_scale = scale * r_ini, scale * c_ini


last_original = None
last_phase = None
for i, original_img in tqdm(enumerate(images)):
    img_out = np.zeros([r_out, c_out])
    path_out = os.path.join(dir_out, 'binary_phase_'+str(i) + '.png')
    img = cv2.resize(original_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    img = img.astype(float)
    if img.max() < th:
        continue
    img = img - bak
    img[img < 0] = 0
    img = img - img.min()
    img = img / img.max()
    img = img + (img == 0) * np.spacing(0.001)

    img_par = (k / 2 / f) * (2 * np.power(sigma, 2) * np.log(img) + np.power(fwhm, 2))
    img_pahse = img_par * (img_par > 0)
    # img_fresnel = np.mod(img_pahse, np.pi*2)

    a = np.floor_divide(img_pahse, np.pi).astype(int)
    img_fresnel = np.bitwise_and(a, np.ones(a.shape, dtype=int))

    img_fresnel_out = image_aligne(img_out, img_fresnel)

    cv2.imwrite(path_out, img_fresnel_out, [cv2.IMWRITE_PNG_BILEVEL, 1])
    last_original = original_img
    last_phase = np.mod(img_pahse, 2*np.pi)

if last_original is not None:
    fig, axes = plt.subplots(1, 2)
    axes[0].imshow(last_original, cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')
    phase_image = axes[1].imshow(img_out, cmap='gray')
    axes[1].set_title('Phase')
    axes[1].axis('off')
    plt.show()
else:
    print('No images passed the intensity threshold; nothing to display.')
