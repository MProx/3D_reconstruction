"""Dense-stereo 3D reconstruction from two handheld views of a scene.

Two frames are captured from a single moving camera, the motion between them is
recovered from matched ORB features, and the pair is rectified so that
corresponding pixels share a scanline. Block matching over the rectified pair
then gives a disparity for nearly every pixel, which reprojects to a point cloud.

The pose comes from an essential matrix, which fixes the direction the camera
moved but not how far. Every distance here is therefore in "baseline units" --
multiples of however far the camera actually travelled -- rather than metres.
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
from cv2.typing import MatLike

from src.camera import Camera
from src.config import Config
from src.logger import Logger


class App:
    """Runs the capture-to-point-cloud pipeline end to end."""

    # Lowe's ratio test. A match survives only when the closest descriptor is
    # clearly closer than the runner up, which throws out the ambiguous matches
    # that repetitive texture produces.
    MATCH_RATIO = 0.8

    # Eight correspondences is the theoretical minimum for an essential matrix
    MIN_MATCHES = 8

    # If a plain homography explains this share of the matches, the two views
    # have no usable parallax: the camera barely moved, or the scene is flat
    MAX_HOMOGRAPHY_RATIO = 0.9

    # Rotation beyond this leaves too little overlap once the pair is rectified
    MAX_ROTATION_DEG = 15

    # Fraction of the baseline that has to be sideways. Block matching searches
    # along rows, so a forward move puts the epipole inside the frame instead.
    MIN_SIDEWAYS_FRACTION = 0.5

    # Disparities at or below this never found a match
    MIN_DISPARITY = 0.5

    # cv2.reprojectImageTo3D parks unmatched pixels at roughly 1e4
    MAX_PLAUSIBLE_DEPTH = 1e4

    # Depth percentiles kept when scaling the plot. The few percent outside are
    # mostly mismatches, and left in they stretch the axes so far that the
    # subject collapses into a corner.
    DEPTH_PERCENTILES = (5, 95)

    def __init__(self):
        self.cfg = Config()
        self.camera = Camera()
        self.logger = Logger()

    def run(self) -> None:
        """Capture a pair of views and display the reconstructed point cloud."""
        img_1, img_2 = self.capture_image_pair()
        frame_size = (img_1.shape[1], img_1.shape[0])

        grayscale_1 = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
        grayscale_2 = cv2.cvtColor(img_2, cv2.COLOR_BGR2GRAY)

        matched_1, matched_2 = self.match_key_points(grayscale_1, grayscale_2)
        rotation, translation = self.estimate_relative_pose(matched_1, matched_2)

        left_view, right_view, rotation, translation = self.order_views_left_to_right(
            img_1, img_2, rotation, translation
        )

        rectified_left, rectified_right, disparity_to_depth = (
            self.rectify_and_undistort(
                left_view=left_view,
                right_view=right_view,
                rotation=rotation,
                translation=translation,
                frame_size=frame_size,
            )
        )

        disparity, matched_pixels = self.compute_disparity(
            rectified_left, rectified_right
        )

        points_3d, usable_pixels = self.project_to_3d(
            disparity, matched_pixels, disparity_to_depth
        )

        self.plot_point_cloud(rectified_left, points_3d, usable_pixels)

    def capture_image_pair(self) -> tuple[MatLike, MatLike]:
        """Grab the two colour views from which to reconstruction the scene."""
        img_1, img_2 = self.capture_images()

        # Rectification maps are built once for a single frame size, so a pair
        # of different shapes cannot be processed together
        if img_1.shape != img_2.shape:
            raise RuntimeError("Both captured views must have the same shape")

        return img_1, img_2

    def capture_images(self) -> tuple[MatLike, MatLike]:
        """Capture and return left and right images"""

        captured_images = []

        self.logger.log(
            "SPACE captures a view (2 needed). Slide the camera sideways between shots,"
        )
        self.logger.log("keeping it pointed the same direction. ESC or q aborts.")

        try:
            while len(captured_images) < 2:
                frame = self.camera.capture_image()
                cv2.imshow("capture", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    # Keep the clean frame, not the one with the overlay drawn on it
                    captured_images.append(frame)
                    self.logger.log(f"Captured view {len(captured_images)}")
                elif key in (27, ord("q")):
                    raise RuntimeError("Aborted before both views were captured")
        finally:
            self.camera.close()
            cv2.destroyAllWindows()

        return captured_images[0], captured_images[1]

    def match_key_points(
        self, grayscale_1: MatLike, grayscale_2: MatLike
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find and pair up features across two views of the same scene.

        Returns the matched pixel coordinates from each view as Nx1x2 arrays,
        ordered so that row i of one corresponds to row i of the other.
        """
        # ORB (Oriented FAST and Rotated BRIEF). fastThreshold is well below the
        # default of 20 because indoor scenes are low contrast, and at the
        # default the detector finds too few corners to work with.
        detector = cv2.ORB.create(
            nfeatures=20000, fastThreshold=5, edgeThreshold=8, nlevels=12
        )
        keypoints_1, descriptors_1 = detector.detectAndCompute(grayscale_1, None)
        keypoints_2, descriptors_2 = detector.detectAndCompute(grayscale_2, None)
        if descriptors_1 is None or descriptors_2 is None:
            raise RuntimeError("ORB found no descriptors in one or both of the images")

        # Take the two nearest descriptors for each feature so the ratio test has
        # a runner up to compare against
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        candidate_pairs = matcher.knnMatch(descriptors_1, descriptors_2, k=2)
        matches = [
            closest
            for closest, runner_up in candidate_pairs
            if closest.distance < self.MATCH_RATIO * runner_up.distance
        ]
        self.logger.log(f"{len(matches)} points matched between images")

        if len(matches) < self.MIN_MATCHES:
            raise RuntimeError(
                f"Need at least {self.MIN_MATCHES} matches, got {len(matches)}"
            )

        matched_1 = np.array(
            [keypoints_1[match.queryIdx].pt for match in matches], dtype=np.float64
        ).reshape(-1, 1, 2)
        matched_2 = np.array(
            [keypoints_2[match.trainIdx].pt for match in matches], dtype=np.float64
        ).reshape(-1, 1, 2)

        return matched_1, matched_2

    def estimate_relative_pose(
        self, matched_1: np.ndarray, matched_2: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Recover how the camera moved between the two views.

        Returns the rotation matrix and a unit-length translation direction that
        together take a point from the first camera's frame into the second's.
        Raises if the pair carries too little parallax to reconstruct from.
        """
        essential_matrix, inlier_mask = cv2.findEssentialMat(
            points1=matched_1,
            points2=matched_2,
            cameraMatrix=self.cfg.CAMERA_INTRINSIC_MATRIX,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0,
        )
        if essential_matrix is None:
            raise RuntimeError(
                "Could not estimate an essential matrix from the provided matches"
            )

        _, rotation, translation, _ = cv2.recoverPose(
            essential_matrix,
            matched_1,
            matched_2,
            self.cfg.CAMERA_INTRINSIC_MATRIX,
            # recoverPose writes its own cheirality result back into the mask
            mask=inlier_mask.copy(),
        )

        self.check_pose_is_usable(
            rotation, translation, matched_1, matched_2, inlier_mask
        )
        return rotation, translation

    def check_pose_is_usable(
        self,
        rotation: np.ndarray,
        translation: np.ndarray,
        matched_1: np.ndarray,
        matched_2: np.ndarray,
        inlier_mask: np.ndarray,
    ) -> None:
        """Reject view pairs that cannot yield depth, and warn about awkward ones.

        A pair related by pure rotation, or taken from almost the same spot,
        carries no depth information at all. Saying so here beats letting the
        pipeline run on and produce a plausible-looking but meaningless cloud.
        """
        rotation_deg = np.degrees(
            np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))
        )

        # A homography can fully explain a pair only when there is no parallax to
        # explain, so comparing its inlier count against the essential matrix's
        # is a direct test for the degenerate case
        _, homography_mask = cv2.findHomography(
            matched_1.reshape(-1, 2), matched_2.reshape(-1, 2), cv2.RANSAC, 3.0
        )
        homography_ratio = homography_mask.sum() / max(inlier_mask.sum(), 1)

        self.logger.log(f"Rotation between views: {rotation_deg:.1f} deg")
        self.logger.log(f"Translation direction: {np.round(translation.ravel(), 3)}")
        self.logger.log(
            f"Homography/essential inlier ratio: {homography_ratio:.2f} "
            "(near 1.0 means no usable parallax)"
        )

        if homography_ratio > self.MAX_HOMOGRAPHY_RATIO:
            raise RuntimeError(
                "The two views are nearly related by a homography. Either the camera "
                "barely translated or the scene is flat, so no depth can be recovered."
            )
        if rotation_deg > self.MAX_ROTATION_DEG:
            raise RuntimeError(
                f"The camera turned {rotation_deg:.0f} degrees between shots, above "
                f"the {self.MAX_ROTATION_DEG} degree limit. Rectifying that much "
                "rotation crops away most of the overlap. Keep the camera pointed "
                "the same way and slide it sideways instead."
            )

        sideways_fraction = abs(translation[0, 0]) / np.linalg.norm(translation)
        if sideways_fraction < self.MIN_SIDEWAYS_FRACTION:
            self.logger.log(
                f"WARNING: only {sideways_fraction:.0%} of the camera's movement was "
                "sideways. Slide it across the scene for a usable depth map."
            )

    def order_views_left_to_right(
        self,
        img_1: MatLike,
        img_2: MatLike,
        rotation: np.ndarray,
        translation: np.ndarray,
    ) -> tuple[MatLike, MatLike, np.ndarray, np.ndarray]:
        """Order the pair so the right-hand view really is the right-hand one.

        StereoSGBM only searches positive disparities, which assumes the second
        camera position sits to the right of the first. Move the camera the other
        way and every depth comes back negative, so swap the views and invert the
        pose (x_1 = R^T x_2 - R^T t) to put the baseline back on +X.
        """
        if translation[0, 0] <= 0:
            return img_1, img_2, rotation, translation

        self.logger.log(
            "Camera moved left between shots; swapping the views to suit StereoSGBM"
        )
        return img_2, img_1, rotation.T, -rotation.T @ translation

    def rectify_and_undistort(
        self,
        left_view: MatLike,
        right_view: MatLike,
        rotation: np.ndarray,
        translation: np.ndarray,
        frame_size: tuple[int, int],
    ) -> tuple[MatLike, MatLike, np.ndarray]:
        """Warp both views onto a common image plane with aligned scanlines.

        Also removes lens distortion in the same pass, since both corrections are
        just a remap and doing them together avoids resampling twice. Returns the
        rectified pair plus the 4x4 matrix that turns a disparity into a 3D point.

        Both views come from one physical camera, so they share intrinsics.
        """
        (
            left_rectify_rotation,
            right_rectify_rotation,
            left_projection,
            right_projection,
            disparity_to_depth,
            _,
            _,
        ) = cv2.stereoRectify(
            self.cfg.CAMERA_INTRINSIC_MATRIX,
            self.cfg.CAMERA_DISTORTION_COEFFICIENTS,
            self.cfg.CAMERA_INTRINSIC_MATRIX,
            self.cfg.CAMERA_DISTORTION_COEFFICIENTS,
            frame_size,
            rotation,
            translation,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )

        left_map_x, left_map_y = cv2.initUndistortRectifyMap(
            self.cfg.CAMERA_INTRINSIC_MATRIX,
            self.cfg.CAMERA_DISTORTION_COEFFICIENTS,
            left_rectify_rotation,
            left_projection,
            frame_size,
            cv2.CV_32FC1,
        )
        right_map_x, right_map_y = cv2.initUndistortRectifyMap(
            self.cfg.CAMERA_INTRINSIC_MATRIX,
            self.cfg.CAMERA_DISTORTION_COEFFICIENTS,
            right_rectify_rotation,
            right_projection,
            frame_size,
            cv2.CV_32FC1,
        )

        rectified_left = cv2.remap(left_view, left_map_x, left_map_y, cv2.INTER_LINEAR)
        rectified_right = cv2.remap(
            right_view, right_map_x, right_map_y, cv2.INTER_LINEAR
        )

        return rectified_left, rectified_right, disparity_to_depth

    def compute_disparity(
        self, rectified_left: MatLike, rectified_right: MatLike
    ) -> tuple[np.ndarray, np.ndarray]:
        """Measure how far each pixel shifts between the rectified views.

        Returns the disparity map alongside a boolean mask of the pixels that
        actually found a match.
        """
        channels = rectified_left.shape[2]

        # P1 and P2 here are SGBM's smoothness penalties, not the projection
        # matrices of the same name from stereoRectify. These are OpenCV's
        # documented defaults, scaled by block size and channel count.
        matcher = cv2.StereoSGBM.create(
            minDisparity=0,
            numDisparities=self.cfg.NUM_DISPARITIES,
            blockSize=self.cfg.BLOCK_SIZE,
            P1=8 * channels * self.cfg.BLOCK_SIZE**2,
            P2=32 * channels * self.cfg.BLOCK_SIZE**2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=2,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

        # StereoSGBM returns fixed-point disparity with 4 fractional bits
        disparity = matcher.compute(rectified_left, rectified_right).astype(np.float32)
        disparity /= 16.0

        matched_pixels = disparity > self.MIN_DISPARITY
        self.logger.log(f"{100 * matched_pixels.mean():.1f}% of pixels got a disparity")

        if not matched_pixels.any():
            raise RuntimeError(
                "No pixel matched. Try a larger NUM_DISPARITIES, or a smaller baseline."
            )

        return disparity, matched_pixels

    def project_to_3d(
        self,
        disparity: np.ndarray,
        matched_pixels: np.ndarray,
        disparity_to_depth: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Turn the disparity map into one 3D point per pixel.

        Returns an HxWx3 array of camera-frame coordinates and a boolean mask of
        the pixels whose depth came out physically plausible. The mask is
        returned rather than edited in place so callers cannot end up holding a
        stale version of it.
        """
        points_3d = cv2.reprojectImageTo3D(disparity, disparity_to_depth)
        depth = points_3d[:, :, 2]

        # Unmatched pixels get parked far away by reprojectImageTo3D, and a
        # non-positive depth means the point landed behind the camera
        usable_pixels = (
            matched_pixels
            & np.isfinite(depth)
            & (depth > 0)
            & (depth < self.MAX_PLAUSIBLE_DEPTH)
        )

        if not usable_pixels.any():
            raise RuntimeError(
                "Pixels matched but none produced a usable depth. This usually means "
                "the two views have almost no sideways baseline between them."
            )

        self.logger.log(
            f"Depth range (baseline units): {depth[usable_pixels].min():.2f} "
            f"to {depth[usable_pixels].max():.2f}"
        )
        return points_3d, usable_pixels

    def clip_to_max_depth(
        self, depth: np.ndarray, in_range: np.ndarray
    ) -> np.ndarray:
        """Drop points sitting more than MAX_DEPTH behind the closest one.

        The cut is measured from the nearest surviving point rather than from
        the camera because the baseline length is unrecoverable, so the same
        distance from the camera means something different in every capture.
        Measuring from the subject makes one MAX_DEPTH work across captures.

        Returns a fresh mask rather than editing the one it was given, so
        callers cannot end up holding a stale copy.
        """
        nearest_depth = depth[in_range].min()
        depth_cutoff = nearest_depth + self.cfg.MAX_DEPTH
        within_max_depth = in_range & (depth <= depth_cutoff)

        self.logger.log(
            f"Closest point at {nearest_depth:.2f} baseline units, keeping the "
            f"{int(within_max_depth.sum())} of {int(in_range.sum())} points within "
            f"MAX_DEPTH={self.cfg.MAX_DEPTH:.2f} of it"
        )
        return within_max_depth

    def plot_point_cloud(
        self,
        rectified_left: MatLike,
        points_3d: np.ndarray,
        usable_pixels: np.ndarray,
    ) -> None:
        """Show the cloud next to the view it came from, draggable to rotate."""
        depth = points_3d[:, :, 2]

        near_clip, far_clip = np.percentile(
            depth[usable_pixels], self.DEPTH_PERCENTILES
        )
        in_range = usable_pixels & (depth >= near_clip) & (depth <= far_clip)

        # Thin the cloud only after the far points are gone, so the budget is
        # spent on the subject rather than on background that will not be drawn
        in_range = self.clip_to_max_depth(depth, in_range)
        rows, cols = np.nonzero(in_range)

        # Matplotlib redraws every point on each mouse drag, so thin the cloud
        # out to keep rotation responsive
        if len(rows) > self.cfg.POINT_CLOUD_MAX_POINTS:
            keep = np.random.default_rng(0).choice(
                len(rows), self.cfg.POINT_CLOUD_MAX_POINTS, replace=False
            )
            rows, cols = rows[keep], cols[keep]

        cloud = points_3d[rows, cols]
        # Colour each point with its own pixel, which makes the cloud far easier
        # to read than a depth ramp once it is being rotated
        colours = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2RGB)[rows, cols] / 255.0
        self.logger.log(f"Plotting {len(cloud)} of {int(in_range.sum())} points")

        # OpenCV camera axes are X right, Y DOWN, Z forward. Send Z into the
        # screen and flip Y so the scene is not upside down.
        plot_x, plot_y, plot_z = cloud[:, 0], cloud[:, 2], -cloud[:, 1]

        figure = plt.figure(figsize=(16, 8))

        ax1 = figure.add_subplot(121)
        ax1.imshow(cv2.cvtColor(rectified_left, cv2.COLOR_BGR2RGB))
        ax1.set_title("Rectified left view")
        ax1.set_xticks([])
        ax1.set_yticks([])

        ax2 = figure.add_subplot(122, projection="3d")
        ax2.scatter(plot_x, plot_y, plot_z, c=colours, s=3, marker=".", linewidths=0)
        ax2.set_title("Point cloud")
        # ax2.set_axis_off()

        # Scale the box to the data so the scene keeps its real proportions
        # instead of being stretched to fill a cube
        axis_spans = [np.ptp(axis) for axis in (plot_x, plot_y, plot_z)]
        ax2.set_box_aspect([span if span > 0 else 1.0 for span in axis_spans])

        # Start near the camera's own viewpoint, lifted a little so depth reads
        ax2.view_init(elev=20, azim=-75)

        figure.tight_layout()
        self.logger.log("Drag inside the 3D plot to rotate the cloud.")
        plt.show()


if __name__ == "__main__":
    app = App()
    app.run()
