import cv2
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image, ImageFormat

def extract_keypoints_from_video(video_path, output_path):
    # Load model
    base_options = python.BaseOptions(model_asset_path="pose_landmarker_full.task")
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        output_segmentation_masks=False
    )
    detector = vision.PoseLandmarker.create_from_options(options)

    # Open video
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total frames: {total_frames}")

    keypoints_list = []
    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Progress logging every 30 frames
        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            fps = frame_count / elapsed
            print(f"Processed {frame_count}/{total_frames} frames  ({fps:.2f} FPS)")

        # Run pose detection
        mp_image = Image(image_format=ImageFormat.SRGB, data=frame)
        result = detector.detect(mp_image)

        if result.pose_landmarks:
            keypoints = []
            for lm in result.pose_landmarks[0]:
                keypoints.append([lm.x, lm.y, lm.z])
            keypoints_list.append(keypoints)
        else:
            keypoints_list.append(np.zeros((33, 3)))

    cap.release()

    # Save output
    keypoints_array = np.array(keypoints_list)
    np.save(output_path, keypoints_array)

    print(f"\nFinished processing {frame_count} frames.")
    print(f"Saved keypoints to {output_path}")
