"""Convert an image stack into grayscale Fresnel phase patterns and display the last result."""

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
import warnings
warnings.filterwarnings('ignore')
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


file_path = 'data/microtube2D 1-10.tif'
dir_out = 'output/'
scale = 5 # upsampling factor
pixel_size = 6.6 * um # pixel size of the SLM in micrometers
f = 3 * mm # focal length of the lens in millimeters
lamda = 488 * nm # wavelength of the light in nanometers
k = 2 * np.pi / lamda
r_out = 1080
c_out = 1920  # dimension of the output image for LCoS-SLM
fwhm_p = 2.5  # FWHM in pixel unit, measured from the original image

fwhm = fwhm_p * pixel_size * scale
sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))

bak = 1500 # background intensity
th = 1500 # intensity threshold for filtering out low-intensity images
images = io.imread(file_path)

_, r_ini, c_ini = images.shape
r_scale, c_scale = scale * r_ini, scale * c_ini
i = 0
last_original = None
last_phase = None
for original_img in tqdm(images):
    i = i+1
    img_out = np.zeros([r_out, c_out])
    path_out = os.path.join(dir_out, 'grayscale_phase_'+str(i) + '.png')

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
    phase = np.mod(img_pahse, np.pi*2)
    img_fresnel = phase / phase.max() * 255
    img_fresnel_out = img_fresnel


    io.imsave(path_out, img_fresnel_out.astype('uint8'))
    last_original = original_img
    last_phase = phase

if last_original is not None:
    fig, axes = plt.subplots(1, 2)
    axes[0].imshow(last_original, cmap='gray')
    axes[0].set_title('Original')
    axes[0].axis('off')
    phase_image = axes[1].imshow(last_phase, cmap='jet', vmin=0, vmax=2*np.pi)
    axes[1].set_title('Phase')
    axes[1].axis('off')
    colorbar = fig.colorbar(phase_image, ax=axes[1], ticks=[0, np.pi, 2*np.pi])
    colorbar.set_ticklabels(['0', r'$\pi$', r'$2\pi$'])
    plt.show()
else:
    print('No images passed the intensity threshold; nothing to display.')

