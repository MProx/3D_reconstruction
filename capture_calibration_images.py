# Import required modules
import time
from pathlib import Path

import cv2
import numpy as np

# Define the dimensions of checkerboard (must match calibrate.py)
CHECKERBOARD = (6, 9)

# Flags used when searching for the checkerboard pattern
FIND_FLAGS: int = (
    cv2.CALIB_CB_ADAPTIVE_THRESH
    + cv2.CALIB_CB_FAST_CHECK
    + cv2.CALIB_CB_NORMALIZE_IMAGE
)

# Directory to save accepted images into
OUTPUT_DIR = Path("calibration_images")

# Camera index to open (default: 0)
CAMERA = 0

# Seconds between capture attempts
INTERVAL = 1.0

# Number of good images to collect before terminating
NUM_IMAGES = 30

# The frame is split into this many cells (rows, cols) to check that boards have
# been seen everywhere. Lens distortion is strongest at the edges and corners, so
# cells that never see a board leave the distortion model guessing there.
GRID = (3, 4)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

camera = cv2.VideoCapture(CAMERA)
if not camera.isOpened():
    raise RuntimeError(f"Could not open camera {CAMERA}")

print(f"Collecting {NUM_IMAGES} images into {OUTPUT_DIR}/")
print("Hold the checkerboard in view. Work it into every cell of the coverage")
print("map, including the corners, and tilt it rather than holding it flat on.")
print("Press 'q' in a preview window to stop early.")

saved = 0
next_capture = time.monotonic()

# Every corner accepted so far, and the outline of each accepted board, so the
# coverage map can be redrawn from scratch each frame
all_corners = []
board_outlines = []
coverage_counts = np.zeros(GRID, int)
last_accepted = None
frame = None


def draw_coverage(frame):
    """Dimmed frame with every accepted board drawn onto it, plus a cell grid."""
    canvas = (frame * 0.25).astype(np.uint8)
    h, w = canvas.shape[:2]
    cell_h, cell_w = h / GRID[0], w / GRID[1]

    # Shade the cells that no board has reached yet
    for row in range(GRID[0]):
        for col in range(GRID[1]):
            if coverage_counts[row, col] == 0:
                x0, y0 = int(col * cell_w), int(row * cell_h)
                x1, y1 = int((col + 1) * cell_w), int((row + 1) * cell_h)
                patch = canvas[y0:y1, x0:x1]
                patch[:] = cv2.addWeighted(
                    patch, 0.6, np.full_like(patch, (0, 0, 90)), 0.4, 0
                )

    # Outline of each board, so pose variety is visible and not just point spread
    for outline in board_outlines:
        cv2.polylines(canvas, [outline], True, (0, 170, 255), 1, cv2.LINE_AA)

    for point in all_corners:
        cv2.circle(canvas, point, 2, (0, 255, 0), -1, cv2.LINE_AA)

    for row in range(GRID[0]):
        for col in range(GRID[1]):
            x0, y0 = int(col * cell_w), int(row * cell_h)
            cv2.rectangle(
                canvas, (x0, y0), (int(x0 + cell_w), int(y0 + cell_h)), (90, 90, 90), 1
            )
            count = coverage_counts[row, col]
            cv2.putText(
                canvas,
                str(count),
                (x0 + 10, y0 + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if count else (80, 80, 255),
                2,
            )

    empty = int((coverage_counts == 0).sum())
    cv2.putText(
        canvas,
        f"{saved}/{NUM_IMAGES} captured   {empty} empty cells",
        (10, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return canvas


def show(window, image):
    try:
        cv2.imshow(window, image)
    except cv2.error as exc:
        raise RuntimeError(
            "Preview windows are unavailable in a headless OpenCV build. "
            "Uninstall opencv-python-headless to get them back."
        ) from exc


try:
    while saved < NUM_IMAGES:
        ok, frame = camera.read()
        if not ok:
            print("Failed to read frame from camera, stopping")
            break

        # Only test the pattern once per interval, but keep draining frames so
        # the preview stays live and the buffer does not go stale
        now = time.monotonic()
        found_now = False
        if now >= next_capture:
            next_capture = now + INTERVAL

            grayColor = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ret, corners = cv2.findChessboardCorners(
                image=grayColor,
                patternSize=CHECKERBOARD,
                flags=FIND_FLAGS,
            )

            if ret:
                found_now = True
                saved += 1
                filename = OUTPUT_DIR / f"calibration_{saved:03d}.jpg"
                cv2.imwrite(str(filename), frame)

                points = corners.reshape(-1, 2)
                for x, y in points:
                    all_corners.append((int(x), int(y)))
                    row = min(int(y / frame.shape[0] * GRID[0]), GRID[0] - 1)
                    col = min(int(x / frame.shape[1] * GRID[1]), GRID[1] - 1)
                    coverage_counts[row, col] += 1

                # Corner order runs along the board, so the convex hull gives a
                # clean outline where connecting the raw sequence would zigzag
                board_outlines.append(cv2.convexHull(points.astype(np.int32)))

                # Keep the accepted frame with its corners drawn on, so the last
                # capture stays on screen for inspection
                last_accepted = cv2.drawChessboardCorners(
                    frame.copy(), CHECKERBOARD, corners, ret
                )
                print(
                    f"[{saved}/{NUM_IMAGES}] Saved {filename} "
                    f"({int((coverage_counts == 0).sum())} cells still empty)"
                )

        preview = frame.copy()
        cv2.putText(
            preview,
            "CAPTURED" if found_now else f"{saved}/{NUM_IMAGES} - looking for board",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0) if found_now else (0, 200, 255),
            2,
        )
        show("live", preview)
        show("coverage", draw_coverage(frame))
        if last_accepted is not None:
            show("last capture", last_accepted)

        # waitKey both paces the loop and pumps the windows' event queues
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Stopped early by user")
            break

    if saved and frame is not None:
        coverage_map = draw_coverage(frame)
        cv2.imwrite("calibration_coverage.jpg", coverage_map)
        show("coverage", coverage_map)
        print("\nCorners per cell:")
        print(coverage_counts)
        empty = int((coverage_counts == 0).sum())
        if empty:
            print(f"{empty} cell(s) never saw the board; expect a weak distortion fit")
            print("there. Re-run and work the board into those regions.")
        else:
            print("Every cell saw the board.")
        print("Saved calibration_coverage.jpg. Press any key in a window to exit.")
        cv2.waitKey(0)
finally:
    camera.release()
    cv2.destroyAllWindows()

print(f"Done. Saved {saved} images to {OUTPUT_DIR}/")
