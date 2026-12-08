import numpy as np

def convolve2d(image, kernel):
    """2D свёртка. Края — дублированием граничных пикселей (edge padding)."""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode="edge")
    h, w = image.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + h, j:j + w]
    return out

def box_kernel(size):
    return np.ones((size, size), dtype=np.float64) / (size * size)

def gaussian_kernel(size, sigma=None):
    if sigma is None:
        sigma = size / 6.0
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()

def box_filter(image, size=3):
    """Бокс-фильтр (скользящее среднее)."""
    return convolve2d(image, box_kernel(size))

def gaussian_filter(image, size=5, sigma=None):
    """Гауссов сглаживающий фильтр."""
    return convolve2d(image, gaussian_kernel(size, sigma))