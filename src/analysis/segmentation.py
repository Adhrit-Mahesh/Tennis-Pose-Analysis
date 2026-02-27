import numpy as np
from scipy.signal import find_peaks

def segment_forehand(elbow_angles):
    """
    elbow_angles: 1D array of elbow angle over time
    returns dictionary of key frame indices
    """

    # 1. Find the backswing peak (maximum elbow bend)
    peaks, _ = find_peaks(elbow_angles, distance=20)
    if len(peaks) == 0:
        return None
    backswing = peaks[0]

    # 2. Find contact point (minimum after backswing)
    forward_swing_region = elbow_angles[backswing:]
    contact = backswing + np.argmin(forward_swing_region)

    # 3. Follow-through peak (next maximum)
    peaks2, _ = find_peaks(elbow_angles[contact:], distance=20)
    follow_through = contact + peaks2[0] if len(peaks2) > 0 else None

    return {
        "backswing": backswing,
        "contact": contact,
        "follow_through": follow_through
    }
