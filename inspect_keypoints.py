import numpy as np

kp = np.load("data/keypoints/ATP Forehands Slo-Mo.npy")
print(kp.shape)
print(kp[0])      # first frame
print(kp[1000])   # random frame
print(kp[-1])     # last frame
