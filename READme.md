# Tennis Pose Analyzer

A pipeline for analyzing tennis forehand mechanics using computer vision. The goal is to take a raw video of someone hitting a forehand and extract meaningful biomechanical data — things like elbow angle at contact, hip rotation, and wrist lag — without needing any specialized sensors or equipment.

## Why

Coaching feedback in tennis is usually qualitative ("keep your elbow up", "rotate your hips more"). This project tries to make that feedback quantitative. If you can track a player's body over time and measure the actual angles at each phase of their swing, you can compare them to benchmarks, track improvement, and give more precise guidance.

## How It Works

The pipeline has four stages that run in sequence.

**Keypoint Extraction** is the foundation. Each frame of the video is passed through MediaPipe's pose estimation model, which identifies 33 landmarks on the body — shoulders, elbows, wrists, hips, knees, and so on — and returns their coordinates. The result is a time series of body positions across every frame of the video.

**Smoothing and Interpolation** cleans up the raw data before analysis. Pose detection isn't perfect: it occasionally misses a frame entirely, or produces jittery landmark positions due to motion blur or occlusion. Missing frames are filled in by interpolating from neighboring valid frames, and then a Savitzky-Golay filter is applied across the time axis to smooth out noise while preserving the shape of the motion curves.

**Stroke Segmentation** identifies the key moments within the swing. Rather than analyzing every frame equally, the pipeline finds three meaningful phases: the backswing peak (where the elbow is most bent), the contact point (where the elbow is most extended), and the follow-through peak. These are detected by looking for peaks and troughs in the elbow angle signal over time, which turns out to be a reliable proxy for the overall swing structure.

**Angle Computation** takes the keypoints at each phase and computes the specific angles a coach would care about — elbow extension, shoulder rotation, hip drive, and wrist lag. Each of these is a simple geometric calculation between three landmarks, but together they give a compact biomechanical summary of the stroke.

## Design Decisions

The pipeline is deliberately linear and modular. Each stage produces a clean output that the next stage consumes, which makes it easy to swap out or improve individual components — for example, replacing the MediaPipe model with a different pose estimator, or adding a more sophisticated segmentation algorithm later.

Segmentation is driven by the elbow angle signal specifically because it correlates well with the natural rhythm of a forehand across different players and styles. Hip or shoulder rotation could also work but are noisier and more style-dependent.

## Requirements

MediaPipe, OpenCV, NumPy, and SciPy. You'll also need to download the `pose_landmarker_full.task` model file from MediaPipe and place it in the project root before running extraction.