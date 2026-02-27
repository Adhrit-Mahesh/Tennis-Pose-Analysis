import numpy as np

def angle(a, b, c):
    """
    Computes angle ABC (in degrees)
    """
    ba = a - b
    bc = c - b
    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))

# ---- Specific tennis angles ---- #

def elbow_angle(frame):
    shoulder = frame[11]   # left shoulder
    elbow = frame[13]      # left elbow
    wrist = frame[15]      # left wrist
    return angle(shoulder, elbow, wrist)

def shoulder_rotation(frame):
    left_shoulder = frame[11]
    right_shoulder = frame[12]
    left_hip = frame[23]
    right_hip = frame[24]
    return angle(left_shoulder, left_hip, right_hip)

def hip_rotation(frame):
    left_hip = frame[23]
    right_hip = frame[24]
    left_knee = frame[25]
    return angle(left_knee, left_hip, right_hip)

def wrist_lag(frame):
    elbow = frame[13]
    wrist = frame[15]
    index_finger = frame[19]
    return angle(elbow, wrist, index_finger)
