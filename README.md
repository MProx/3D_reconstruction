# Stereo 3D Reconstruction using OpenCV

This repo demonstrates dense-stereo 3D reconstruction using OpenCV. The goal is to generate a point cloud approximating a 3D scene, based on two 2D images.

## Setup
Ensure that the [uv package manager](https://docs.astral.sh/uv/) is installed on your system. Clone this repo and cd into it, and then install dependencies by running `uv sync`.

in `src/config.py`, the `CAMERA_INTRINSIC_MATRIX` and `CAMERA_DISTORTION_COEFFICIENTS` are defined, but these need to be recalibrated for the camera in use. 
* Use the `capture_calibration_images.py` script to capture a series of 30 images with a 6X9 chessboard pattern visible in the frame (see [here](https://longervision.github.io/2017/03/16/ComputerVision/OpenCV/opencv-internal-calibration-chessboard/) for more information)
* Use the `calibrate.py` script to generate the values for the `CAMERA_INTRINSIC_MATRIX` and `CAMERA_DISTORTION_COEFFICIENTS` config parameters, and update `src/config.py`

## Execution
* Run `uv run main.py`.
* When prompted, press the spacebar to capture an image. 
* Move the camera laterally approximately 5cm, either left or right.
* Press the spacebar again to capture a second image
* The rectified left image will be displayed on screen, alongside a reconstructed 3D point cloud. Click and drag the point cloud to change perspective. 
* If insufficient depth information can be extracted from the two images, either an exception may be raised or the resulting 3D point cloud may be distorted. 

## To do: 
* Capture images directly in the `calibrate.py` script instead of in a separate script
* Improve unit test coverage
* Use two simultaneous images with sepatare USB webcams mounted on a frame instead of sequential images. Use a known geometry in the code for these (translation and rotation) instead of discovring it dynamically. This will allow depth estimates in metres instead of in abstract "baseline units".