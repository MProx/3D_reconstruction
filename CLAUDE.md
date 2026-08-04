# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

Dense-stereo 3D reconstruction from two handheld views taken with a single moving
camera. The pipeline is: capture two frames → match ORB features → recover
relative pose from the essential matrix → rectify → block-match for disparity →
reproject to a point cloud.

Because pose comes from an essential matrix, the baseline length is unrecoverable.
**All depths are in "baseline units", never metres.** Keep that distinction in any
new code, comment, or log message — it is the single easiest thing to get wrong here.

## Layout

| Path | Role |
| --- | --- |
| [main.py](main.py) | The whole pipeline, as `App`. Entry point: `uv run main.py`. |
| [src/config.py](src/config.py) | `Config` — all tunables as class constants. |
| [src/camera.py](src/camera.py) | `Camera` — thin wrapper over `cv2.VideoCapture`. |
| [src/logger.py](src/logger.py) | `Logger` — wrapper over stdlib `logging`. |
| [src/exceptions.py](src/exceptions.py) | Project exception types. |
| [capture_calibration_images.py](capture_calibration_images.py) | Collects checkerboard images into `calibration_images/`. |
| [calibrate.py](calibrate.py) | Derives intrinsics + distortion from those images. |
| [tests/](tests/) | pytest suite; fixtures live in [tests/conftest.py](tests/conftest.py). |

## Commands

```sh
uv sync                     # install deps (uv is required; do not use pip)
uv run main.py              # run the reconstruction pipeline
uv run pytest               # run the test suite
uv run python calibrate.py  # recompute camera intrinsics
```

Note that `main.py` and the calibration scripts open camera and GUI windows, so
they cannot be run non-interactively. Do not try to verify a change by running
them — write a test, or ask the user to run it.

## Code style

The existing code has a distinctive and deliberate style. Match it.

**Comments explain *why*, never *what*.** This is the strongest convention in the
repo and the most important one to preserve. Every magic number and every
non-obvious OpenCV call carries a comment giving the reason behind it. For example:

```python
# ORB (Oriented FAST and Rotated BRIEF). fastThreshold is well below the
# default of 20 because indoor scenes are low contrast, and at the
# default the detector finds too few corners to work with.
```

Do not add comments that restate the code (`# increment the counter`). Do add one
whenever a reader would otherwise ask "why that value?" or "why that order?".

**Named constants, not literals.** Tunables the user might change go in `Config`.
Algorithmic thresholds that belong to one class go at the top of that class as
`UPPER_SNAKE_CASE` constants with an explanatory comment (see `App.MATCH_RATIO`,
`App.MIN_SIDEWAYS_FRACTION`). Never inline a bare number into a call.

**Type hints on every function signature**, including return types. OpenCV images
are `MatLike` (`from cv2.typing import MatLike`); raw arrays are `np.ndarray`.

**Docstrings on every class and public method.** One summary line, then a blank
line and a paragraph when the function has a subtlety worth explaining (what it
returns, what it rejects, why it does it that way). Single-line docstrings are
fine for genuinely simple methods.

**Naming:** descriptive over terse. `rectified_left`, `disparity_to_depth`,
`usable_pixels` — not `rl`, `Q`, `mask`. Prefer keyword arguments on OpenCV calls
with long or ambiguous positional signatures.

## Structure and error handling

**One step per method.** `App.run()` reads as a list of pipeline stages, each
delegating to a method that does one thing and returns its result. New pipeline
work should extend that shape rather than growing an existing method.

**Return new values, don't mutate arguments.** `project_to_3d` returns a fresh
mask instead of editing the one it was given, specifically so callers cannot end
up holding a stale copy. Follow that.

**Fail loudly on degenerate input.** A pair of views with no parallax will still
produce a plausible-looking but meaningless point cloud, so the pipeline actively
checks for that (`check_pose_is_usable`) and raises. When adding a stage, ask what
silently-wrong output it could produce and guard against it.

**Error messages tell the user what to do differently.** Compare:

```python
raise RuntimeError(
    "The two views are nearly related by a homography. Either the camera "
    "barely translated or the scene is flat, so no depth can be recovered."
)
```

Not `raise RuntimeError("bad input")`.

**Use `Logger`, not `print`.** Instantiate as `self.logger = Logger()` and call
`self.logger.log(...)`. Log the diagnostic numbers a user would need to debug a
bad reconstruction (match counts, rotation, inlier ratios, depth range) — the
existing code does this at every stage and it is worth keeping.

**Release hardware in `finally`.** Anything that opens a camera or a GUI window
must release it and call `cv2.destroyAllWindows()` on every exit path.

## Testing

- pytest, with `testpaths = ["tests"]` in [pyproject.toml](pyproject.toml).
- Hardware is mocked via `monkeypatch.setattr` on the `cv2` symbol *as imported by
  the module under test* (e.g. `"src.camera.cv2.VideoCapture"`), not on `cv2`
  globally. Shared fixtures go in [tests/conftest.py](tests/conftest.py).
- Test the behaviour the wrapper adds, not OpenCV itself. `tests/test_camera.py`
  is the model: it checks the device index, the failed-read error, and release.
- Assert on call counts and `call_args_list` before *and* after the action, so a
  test cannot pass on a call that never happened.
- Module-level docstrings on test files explain what is being covered and why.

## Known rough edges

Worth fixing when touching nearby code, but don't go out of your way:

- `calibrate.py` and `capture_calibration_images.py` are top-level scripts with no
  `main()` or `if __name__ == "__main__"` guard, unlike `main.py`. They also use
  `print` rather than `Logger` (`capture_calibration_images.py`) and use
  camelCase locals (`grayColor`) inconsistent with the rest of the codebase.
- `src/exceptions.py` defines `CameraCaptureError`, but the pipeline raises bare
  `RuntimeError` everywhere else. New failure modes should get a named exception.
- `CHECKERBOARD = (6, 9)` is duplicated between the two calibration scripts, with
  a comment noting they must match — it belongs in `Config`.
- Camera intrinsics are hardcoded in `Config` and must be regenerated per camera;
  `calibrate.py` prints them but does not write them anywhere.
- Trailing-underscore attributes (`self.cam_`, `self.logger_`) mark
  "internal" — a C++ habit rather than a Python one. Consistent within the repo,
  so leave existing ones alone; prefer a leading underscore for anything new.
