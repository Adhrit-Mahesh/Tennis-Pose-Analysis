import numpy as np
from scipy.signal import savgol_filter

def smooth_keypoints(kp, window=9, poly=3):
    """
    kp: numpy array (frames, 33, 3)
    returns smoothed keypoints of same shape
    """
    # Apply Savitzky–Golay smoothing along the time axis
    smoothed = savgol_filter(kp, window_length=window, polyorder=poly, axis=0, mode="nearest")
    return smoothed

def interpolate_missing(kp):
    """
    Replace all-zero frames with interpolated values.
    """
    kp = kp.copy()
    mask = np.any(kp != 0, axis=(1,2))
    valid_idx = np.where(mask)[0]

    for i in range(kp.shape[1]):      # 33 landmarks
        for j in range(3):            # x, y, z
            values = kp[valid_idx, i, j]
            kp[:, i, j] = np.interp(np.arange(kp.shape[0]), valid_idx, values)

    return kp
