import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from filters import convolve2d

def _uniform_kernel(size):
    return np.ones((size, size), dtype=np.float64) / (size * size)

def local_mean_std(image, size):
    """Локальное среднее и СКО в окне size x size."""
    k = _uniform_kernel(size)
    mean = convolve2d(image, k)
    mean_sq = convolve2d(image * image, k)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return mean, np.sqrt(var)

def local_min_max(image, size):
    """Локальные min и max в окне size x size."""
    p = size // 2
    padded = np.pad(image, p, mode="edge")
    win = sliding_window_view(padded, (size, size))
    return win.min(axis=(2, 3)), win.max(axis=(2, 3))

def _binarize(image, threshold):
    return np.where(image > threshold, 255, 0).astype(np.uint8)

def niblack(image, size=15, k=-0.2):
    """Метод Ниблэка: T = m + k * s."""
    mean, std = local_mean_std(image, size)
    return _binarize(image, mean + k * std)

def bernsen(image, size=15, contrast=15.0):
    """Метод Бернсена: T = (min + max)/2; при слабом контрасте — глобальное среднее."""
    mn, mx = local_min_max(image, size)
    mid = (mn + mx) / 2.0
    global_t = image.mean()
    t = np.where((mx - mn) < contrast, global_t, mid)
    return _binarize(image, t)

def adaptive_threshold(image, size=15, C=5.0):
    """Адаптивный порог: T(x,y) = mean_окна - C."""
    mean, _ = local_mean_std(image, size)
    return _binarize(image, mean - C)