# Offline Camera–LiDAR Calibration and Visualization for ROS 2

[中文版本](README.md)

A pure-Python toolkit that reads ROS 2 rosbag2 (`.db3`) files without a ROS GUI. It provides
checkerboard camera intrinsic calibration, circle-hole detection with SVD extrinsic solving,
Open3D / 2D validation, RGB-colored point clouds, and a live colorization node.

The "Pipeline" dropdown in the GUI header switches between two **independent** features;
the camera–LiDAR pipeline is shown by default:

- **Camera–LiDAR calibration**: a complete four-stage pipeline (acquisition → intrinsics →
  extrinsics → visualization) that solves `T_cam_lidar` from bag images and point clouds
  (methods A/B/C).
- **Hand–eye calibration (experimental)**: a separate three-stage pipeline (topic setup /
  recording → extraction & detection & AX=XB solving → result inspection) that reads real rosbag2
  images and end-effector poses, detects the target with camera-side solvePnP, and solves
  `T_gripper_cam` (eye-in-hand) or `T_base_cam` (eye-to-hand). Topics are configured
  separately and are placeholders by default; fill in the topics used by your bag.

## Directory layout

```
offline_calib_ros2/
├── config/     # config and results: intrinsics.json / calibration.json / settings.json / hand_eye.json / targets/
├── data/       # data: rosbag2/ / calib_extract/ / calib_imgs/ / calib_marked/ / hand_eye/
├── output/     # derived outputs: overlay_*.png / viz_report/ / intrinsic_preview/ / debug images
├── web_3d/     # 3D front end
├── gui/        # Flask GUI: routes, scene builder, single-page front end, shared state
├── detectors/  # unified detector contract: one detect(scene, target, cfg) implementation per target
├── scripts/    # acquisition scripts (called by GUI stage 0), live node, helper scripts
├── hand_eye.py           # AX=XB solver (Park–Martin rotation + translation LS + SE(3) refine)
├── hand_eye_extract.py   # hand–eye bag extraction: images + end-effector poses + frame pairing
├── hand_eye_pipeline.py  # hand–eye pipeline: camera detection → solve → separate result file
└── *.py                  # calibration modules and GUI entry point calib_gui.py (scene_model.py: unified scene)
```

`config/settings.json` persists everything editable in the GUI: the bag root directory, the
confirmed image/point-cloud topics, and two independent configuration groups — **method A**
uses the top-level `intrinsics` (K/D), `geometry` and `roi_db`; **method B** uses its own
`method_b` block (its own K/D plus checkerboard `pattern` / `square_m`). Neither overwrites
the other. If method B has never been saved, it starts from `intrinsics.json`; once saved,
`method_b` takes precedence. `calibration.json` (extrinsics) and `intrinsics.json`
(intrinsics) also live in `config/`, and are read by GUI validation and the live node.

**Target definitions** (`config/targets/*.json`) declare each target's type, feature layout and
default geometry: `circle_aruco.json` (four holes + ArUco, circle-center pairing) and
`chessboard.json` (checkerboard, plane registration). The active target is selected by
`target_id` in `settings.json`; API: `GET/POST /api/targets`. Switching targets clears the
`geometry` override (which belongs to the previous target) and uses the new target's defaults.
Detection goes through the unified contract in `detectors/` —
`detect(scene, target, cfg) → Detection`; registered types are listed by `GET /api/detectors`.
Adding a target only requires registering a Detector, with no pipeline changes. Scenes use a
single in-memory `Scene` model (`scene_model.py`) whose output is field-for-field compatible
with `calibration.json` scenes, so quality diagnosis, 3D views and overlays all consume it.

## Open-source release and first run

Released under the MIT License (see `LICENSE`). To protect sensor calibration parameters and
private data, the following paths are excluded by `.gitignore` and never enter the repository:
`config/*.json`, `data/`, `output/`, `dog2_data/`. Only two **sanitized templates** are kept:
`config/settings.example.json` and `config/intrinsics.example.json`.

After cloning, prepare the workspace in this order (the example values are placeholders and
must not be used for real calibration):

```bash
python -m pip install -r requirements.txt
cp config/intrinsics.example.json config/intrinsics.json   # placeholder intrinsics so the app starts
cp config/settings.example.json  config/settings.json      # placeholder topics / geometry
python calib_gui.py                                        # open the GUI and run stages 1-3
```

Real intrinsics must come from stage 1 (checkerboard calibration) overwriting
`config/intrinsics.json`. Topics, ROIs and absolute bag paths in `settings.json` are written
automatically after confirmation in the GUI. Do not commit real K/D, topic names, absolute
paths or rosbag data to a public repository. `requirements.txt` is the canonical dependency
file; `requirement.txt` is kept as a compatibility alias — keep both in sync.

**Run the unit tests** (core algorithms use synthetic data; no bag or camera required):

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

Coverage includes board slot layout, ArUco ID-order enumeration (with noise), checkerboard
plane extrinsic accuracy and degeneracy detection, and frame-pair synchronization. CI runs
the suite on every push and pull request.

## Conventions

- Extrinsic direction: `p_cam = T_cam_lidar · p_lidar` (camera ← LiDAR).
- Bags are read with `rosbags.rosbag2.Reader` + `deserialize_cdr` — pure Python, no ROS
  installation needed. Default image topic `/business_vis_image_raw`, default point-cloud
  topic `/points2` (Livox, `point_step=26`). Before extraction, use "Select Bag Scene →
  Topic Confirmation" in stage 2 to scan the selected bags (topic types and message counts
  are listed), then confirm the image and cloud topics manually; the confirmed values are
  written to `settings.json`. Extraction validates that both topics exist in every bag and
  refuses to start on a mismatch, showing candidates instead of silently switching topics
  (the CLI batch path still falls back when there is exactly one candidate).
- The single source of intrinsics is `config/intrinsics.json` (stage 1 result): current
  fx ≈ 331.6, fy ≈ 331.0, cx ≈ 322.1, cy ≈ 255.5 and
  D ≈ [0.083, -0.109, -0.0008, 0.0020, 0.045]. The `plumb_bob` distortion model is used
  throughout (`solvePnP`, projection and RGB mapping); treating D as zero is not supported.
  Re-running stage 1 and clicking "Apply intrinsics" updates this file; K/D edited directly
  in the GUI are stored separately in `settings.json`.
- Calibration target: a white board with four ArUco markers (DICT_6X6_250, IDs 1/2/4/3) and
  four through-holes. In the point cloud the holes appear as **boundary arcs**, not bright
  rings, so detection uses boundary points plus RANSAC circle fitting.

## Camera intrinsic calibration (stage 1)

Standalone module `chessboard_calib.py`:

```bash
python chessboard_calib.py --folder data/calib_imgs                     # image folder
python chessboard_calib.py --bag rosbag2_2026_11_17-17_28_52            # one rosbag2 image topic
python chessboard_calib.py --bag bag1 bag2 bag3                        # merge images from several bags
python chessboard_calib.py --bag bag1 bag2 --bag-root D:\data\rosbag2   # custom bag root
python chessboard_calib.py --folder data/calib_imgs --cols 7 --rows 4 --square 0.08
python chessboard_calib.py --folder data/calib_imgs --auto-select       # reject low-quality views
```

- **Bag roots are scope-isolated**: five independent scopes — intrinsics (`intrinsic`),
  extrinsic methods `a`/`b`/`c`, and `hand_eye`. Extraction data directories are isolated too
  (A keeps `data/calib_extract/`, B/C use `data/calib_extract_b/` and `data/calib_extract_c/`,
  hand-eye uses `data/hand_eye/`). Changing one scope never affects the others. Each card's
  "Bag root directory" applies only to its own scope (picking a folder auto-applies; switching
  extrinsic method loads that method's own path and bag list). Values persist in
  `config/settings.json` under `bag_roots` (the legacy top-level `bag_root` is migrated to all
  scopes as initial values). APIs: `GET /api/scope_paths`, `GET/POST /api/bag_root?scope=<scope>`,
  `GET /api/bags?scope=<scope>`.
- **Multi-bag selection**: stage 1 "From Bag packages (multi-select)" supports several bags
  (select all / clear / refresh). Images from each bag's image topic are merged in proportion
  (`load_from_bags`, at least 16 frames per bag, total bounded by a budget), giving more
  diverse viewpoints and better observable distortion.
- Input: `--folder` (png/jpg/bmp/tif) or `--bag` (image topic, repeatable). **Choose one
  selection mode**:
  - Manual (default): uniformly sample up to `--max-images` frames by file name / frame order.
  - Automatic (`--auto-select` or GUI toggle): use **all** candidate images, iteratively
    reject outliers by per-frame reprojection error, and keep the subset with the lowest RMS.
    Rejection requires error > 2× median **and** above a threshold (1.5 px fixed on CLI,
    `auto_err_px` adjustable in the GUI); at least half the candidates are retained to avoid
    overfitting. Output additionally contains `n_candidates / n_rejected / rejected / history`.
- `--cols/--rows` are **inner corner counts** (OpenCV convention, one less than square
  count); `--square` is the square side length in meters.
- **Note**: the lowest RMS does not necessarily mean the best intrinsics. Excessive
  rejection overfits and biases focal length; the default 1.5 px is conservative. Adjust for
  your resolution and image quality, and inspect viewpoint coverage.
- Output: `config/intrinsics.json` (K/D, size, RMS, per-frame errors, source) and
  `output/intrinsic_preview/*.jpg` (annotated corners).
- If the pose-angle spread of detected boards is too small, the GUI suggests capturing more
  viewpoints — distortion terms require multiple orientations to be observable.
- Click "Apply to extrinsic calibration" (or write K/D into stage 2 directly) to pass the
  result as `intrinsics_override`.
- Validation on 30 images in `data/calib_imgs/`: RMS ≈ 0.171 px, fx ≈ 331.6.

## Quick start

### 1. GUI (recommended) — acquisition plus three-stage pipeline

```bash
python calib_gui.py          # then open http://127.0.0.1:5089
```

The GUI top bar is the full pipeline, executed left to right:

| Stage | Page | What it does |
|---|---|---|
| **0 Acquisition** | stage 0 | Discover ROS 2 topics; record a bag with required image/cloud topics (plus optional topics, camera_info, tf); collect checkerboard images from a live topic, a bag or an image folder. Calls `scripts/record_bag.py` and `scripts/collect_calib_img.py` in the background with live logs, then refreshes bag/image sources for later stages. |
| **1 Intrinsics** | stage 1 | Set the bag root (`intrinsic` scope, fully independent from extrinsics and hand-eye, persisted); detect checkerboard corners and run Zhang calibration to obtain K/D from **several rosbag2 files or an image folder**; switch between manual count and automatic outlier rejection; save to `config/intrinsics.json`; "Apply to extrinsic calibration" fills stage 2 and persists. |
| **2 Extrinsics** | stage 2 | Bag root and extraction data are **isolated per method A/B/C**; switching method loads that method's own path and bag list. Select bags → **confirm topics** (scan actual topics, confirm/adjust image and cloud topics, "use recommended" available) → "Auto-extract config" → "Extract data" → (optional) **LiDAR ROI confirmation** → "Start calibration" → read the extrinsic matrix, RMSE and overlays. Topic scanning starts automatically on entry; topics are validated before extraction and a mismatch lists candidates and blocks the run. Extraction logs show topics/frame counts per bag plus an "N/M succeeded" summary and refresh the "extracted" badge (any of sampled images, accumulated cloud, or frame-sync data counts). |
| **3 Validation** | stage 3 | **Quality diagnostics** (3D view of board poses across bags: LiDAR/camera frames, normal-density sphere, error lines) plus interactive 3D (geometry check / RGB point cloud / camera view / frame-synchronized view / adjustable time window), **static image output** (2×2 composite with low-intensity filtered RGB mapping) and reprojection overlays. |

Every local data-path field (bag root ×3, checkerboard image folder ×2) has a "Select…" button
that opens a unified browser: navigate drives, double-click subfolders, click a folder to select
and confirm to fill the field. `/api/fs/browse` is read-only.

Stage 2 begins with a "Data preparation · Select Bag Scene" card to set the current method's
bag root, confirm topics and extract data. The **extrinsic method** dropdown then switches between
independent configuration panels (ROI only in A, checkerboard spec only in B, ring detection in C).
Runtime logs, calibration results and reprojection overlays on the right are shared by all methods.
Results are saved separately and never overwrite each other:

- **Method A (default, circle-hole board)**: point-to-point SVD between ArUco-derived camera
  centers and RANSAC-detected LiDAR hole centers; fully automatic, highest accuracy
  (currently 4.65 mm / 0.48 px). "LiDAR ROI confirmation" is an optional manual seed for
  this method, not a separate calibration method.
- **Method B (checkerboard plane, alternative)**: automatically detect checkerboard corners
  and run `solvePnP` to get the board pose (`chessboard_calib.detect_board_pose()`); on the
  dedicated 3D page `/view_chessboard3d`, **manually click the board surface**, fit a plane
  normal by spherical-neighborhood PCA (`/api/cb_ext/pick_plane`), then register multiple
  plane-to-plane views (`chessboard_extrinsic.solve_extrinsic()`: Kabsch rotation seed +
  SciPy point-to-plane least squares). Result: `config/calibration_chessboard.json`. It does
  not depend on circle holes or RANSAC, so it suits scenes where hole detection fails.
  Usage: fill in method B's own K/D and checkerboard spec → "Save config" (writes
  `settings.json: method_b`, isolated from method A; unsaved state falls back to
  `intrinsics.json`) → "Open 3D board picker" (the first selected bag is pre-picked; corner
  detection uses method B's config) → left-click the board → confirm image corners →
  "Add this view"; collect **at least 3 views with clearly different board orientations**
  (identical orientations are reported as unobservable rotation about the normal), then
  click "Joint solve". After solving, "Adopt as official extrinsics" writes
  `calibration.json` (the previous file is backed up as
  `calibration_before_chessboard.json`) so 3D visualization and RGB mapping update
  immediately. Verified on synthetic data: 0.1° rotation and 2.7 mm translation error at
  2 mm noise.
- **Method C (high-reflectivity rings, experimental)**: the camera side is identical to
  method A (ArUco → circle centers); the LiDAR side extracts high-reflectivity rings from
  intensity (Otsu 128 bins + foreground p15 + relative high → max, voxel max-intensity
  retention → Euclidean clustering → Huber IRLS circle fit → 0.5×0.4 m rectangle filter),
  ported from FAST-Calib2. Currently only a **detection preview** is provided
  (`/api/ring_ext/detect`); no extrinsic solving. The algorithm chain is verified on
  synthetic ring clouds (center recovery error < 1 mm), but intensity thresholds and
  clustering parameters need real high-reflect board data; the current hollow-hole board
  is not applicable. Target definition: `config/targets/high_reflect_ring.json` (read-only
  default template). The method C panel is split into three independent cards: "Board specs"
  (hole spacing / ring radius / ArUco size / QR spacing / ID order), "Intensity / clustering /
  circle-fit parameters" (all 11), and "Detection preview". Specs and detection parameters
  each have their own Save and Reset buttons, writing separately to
  `settings.json: method_c.geometry` and `method_c.detection` (an override layer that leaves
  the target file untouched and stays isolated from A/B). Resetting one card clears only its
  own sub-block, leaving the other card's confirmed values intact. "Detect preview" uses the
  current form values immediately with no restart. Confirm intensity/clustering values on real
  high-reflect board data.

### Hand–eye calibration (real-bag pipeline)

Switch to "Hand–eye calibration (experimental)" from the top pipeline dropdown. This is a
three-stage page, parallel to and fully isolated from the camera–LiDAR pipeline:

- **⓪ Topic setup / recording**: `config/hand_eye.example.json` is a read-only template;
  `config/hand_eye.json` is the human-confirmed override. Image topic, pose topic,
  `pose_type` (`tf` / `pose`), base/tool frames and camera_info topic live here. Defaults are
  `/PLACEHOLDER/...` placeholders and are never silently substituted. The GUI discovers ROS2
  topics, inspects bag topics with one-click candidate fill, and records with
  `ros2 bag record` (sqlite3) in the background. The page follows the camera–LiDAR stage 0
  layout: topic discovery / recording / bag confirmation on the left, a 460 px record log
  on the right.
- **① Extraction & detection & AX=XB solving** (one page): the data-preparation card follows
  the camera–LiDAR stage 2 "Data preparation · Select Bag Scene" layout — bag root config,
  a multi-select bag list with extracted/not-extracted tags, and a topic-confirm panel
  (scan actual topics, apply suggestions, confirm and save to `config/hand_eye.json`).
  Multiple checked bags can be extracted in one run. `hand_eye_extract.py` reads real
  bags with rosbags and pairs image frames with end-effector poses by bag receive time
  (configurable tolerance), writing `data/hand_eye/<bag>_hand_eye.npz` plus per-frame PNGs.
  Camera-side chessboard / ArUco solvePnP with the same distorted intrinsics produces
  `T_cam_target`, after which eye-in-hand solves `T_gripper_cam` and eye-to-hand solves
  `T_base_cam`. Park–Martin quaternion linear solution (rotation) → linear least squares
  (translation) → scipy SE(3) nonlinear refinement. Warns on nearly collinear rotation axes;
  static frames can be filtered by a minimum-motion threshold. Extraction and solver logs share
  a single "Run log" panel on the same page.
- **② Result inspection**: X matrix, number of relative-motion pairs, median reprojection
  error, rotation/translation residuals and degeneracy diagnostics. Results are written to
  `config/hand_eye_result.json` only — never to `calibration.json`.

Without robot data, stage ① offers a collapsible "synthetic demo / manual poses" section:
synthetic poses with known ground truth verify the math chain; these runs do not write a
result file. Synthetic data recovers X exactly without noise; with 0.5 mm noise, rotation
error < 0.1° and translation error < 0.4 mm (`tests/test_hand_eye.py`,
`tests/test_hand_eye_bag.py`).

`joint_states` plus forward kinematics (URDF/FK) is not integrated: publish an end-effector
TF or PoseStamped on the robot side, then set `pose_type=tf` / `pose`. Real accuracy must be
confirmed with robot data.

**API**: `GET/POST /api/hand_eye/config`, `POST /api/hand_eye/topics`,
`GET /api/hand_eye/bags`, `POST /api/hand_eye/bag_topics`,
`POST /api/hand_eye/record` + `/record/status` + `/record/stop`,
`POST /api/hand_eye/extract`, `POST /api/hand_eye/solve_bag`, `GET /api/hand_eye/result`;
plus `POST /api/hand_eye/demo` and `/api/hand_eye/solve` for data-free verification.

- Stage 1 defaults to **7×4 inner corners and 0.08 m squares** (matching
  `scripts/collect_calib_img.py` and `chessboard_calib.py`); change them on the page for a
  real board. It uses standard Zhang calibration (`cv2.findChessboardCorners` +
  `cornerSubPix` + `calibrateCamera`) with a viewpoint-diversity warning.
- Stage 1 writes `config/intrinsics.json`; stage 2 K/D defaults to it and "Auto-extract
  config" also reads it. K/D, board geometry, confirmed ROIs and topics edited in the GUI
  are written to `config/settings.json` and restored on restart.
- **Topic confirmation** (stage 2, "1 Select Bag Scene"): scanning is read-only metadata
  (topic type/message count/presence across bags) and offers a "use recommended topics"
  button for unique candidates. Confirmation requires an explicit click on "Confirm topics
  and save"; extraction checks that both topics exist in each bag and refuses otherwise.
  Scan API: `POST /api/bag_topics` (optional `bags`, `bag_root`); confirmation writes
  `IMG_TOPIC`/`PC_TOPIC` through `POST /api/config`.
- **LiDAR ROI confirmation** (stage 2, "4 LiDAR ROI confirmation"): `auto_roi` locates the
  density peak of bright points and fits a plane normal (any principal axis is accepted,
  not only +x). When automatic fitting fails, `roi_seed()` supplies a **manual initial box**
  from the high-intensity peak neighborhood; the 3D editor still opens (`auto_ok=false`)
  and the confirmed box is used directly. "Generate ROI preview (3D box)" opens a
  full-screen point-cloud editor (`web_3d/roi.html`, route `/roi3d`): drag to rotate, wheel
  to zoom, right-drag to pan; yellow box = current ROI with six live sliders, magenta =
  automatic/initial box, green spheres = the four detected hole centers (or "detection
  failed — adjust manually"), gray-white = high-intensity points. Fit the box around the
  board and click "Apply this ROI to main page". Six numbers can also be edited inline
  (`xmin,xmax,ymin,ymax,zmin,zmax`). During calibration `auto_calibrate(roi_db=...)` uses
  confirmed boxes directly and refits the plane on bright points inside the box
  (`roi_source=user-confirmed`); **a failed `auto_roi` no longer blocks calibration**, and
  unconfirmed bags still use the automatic path. API: `/api/roi_preview?bag=...` returns
  `roi`/`auto_ok`/`auto_reason`/`roi_info`, hole centers, a 2D image and downsampled
  `cloud_xyz`/`cloud_int` (base64 float32, bright points prioritized) for 3D rendering.
- Direct links: `?stage=0|1|2|3`; `?tab=view3d` opens the 3D view. The service runs on port
  5089 with 3D built in — no separate server needed.

### 2. One-command CLI

```bash
python run_all.py --extract --no-gui   # extract + calibrate + validate, no window
python run_all.py --no-gui             # recalibrate from already extracted data
```

CLI and GUI share `calibration_pipeline.py`: the bag list comes first from human-confirmed
ROIs in `settings.json` (not from a stale hardcoded list), and calibration plus overlay
generation use the same implementation, so both paths agree. `--extract` scans the raw bag
directory first.

### 3. Interactive 3D visualization (built into the GUI)

Run `python calib_gui.py`, then switch to the interactive 3D tab. Three.js/WebGL provides
**drag to rotate, wheel to zoom, right-drag to pan** — not a static image. Two views:

| View | Contents |
|---|---|
| **Geometry check** | intensity-colored point cloud + camera frustum (blue) + center spheres (green = LiDAR, red = camera) + fitted hole rings (cyan) + **fitted board outline (yellow)** + error lines (orange, ×20) + two coordinate frames |
| **RGB point cloud** | two **coloring schemes** in the Scene dropdown: ① **accumulated + single image (default, sharpest features)**: one global z-buffer for the whole accumulated cloud against one sampled image, so multi-frame board scans overlap and QR/hole contrast is highest; ② **frame-synchronized (strict time)**: every point is colored from its own paired frame, and **all frames' points go through one global z-buffer** (per-frame z-buffering would erase QR texture because single frames are sparse). Pairing uses bag receive timestamps — image and cloud `header.stamp` clocks differ by about 3.45 hours and are unusable. Select with `/api/scene?mode=accum|sync`; meta `color_mode` / `frame_stats.zbuf_scope` indicates the mode. Bags without frame data fall back to `accum`. Outside-image points can be dimmed, neutral gray or hidden; helper elements are off by default and can be toggled. |

**Fitted board outline** (geometry view, separate toggle): reuses the same four LiDAR hole
centers as the ring fit. In-plane axes are distinguished **by actual side length** — the
longer of the two edges from center 0 (≈ hole width `dw = 0.5 m`) is the board width axis, the
shorter (≈ `dh = 0.39 m`) the height axis, independent of center numbering (LiDAR `sort_ccw`
and camera `board_geometry` use different orders, so a fixed index would rotate the
rectangle by 90°). Dimensions are the physical outer half-sizes
`BOARD_HALF_W/H = 0.70/0.52 m` (manually measured, larger than the 0.63/0.43 printed marker
area), i.e. 1.40 × 1.04 m. Adjust in `config.py` or, more conveniently, in stage 2
"Board geometry" via **board length / board width** (POST `/api/config`, applied immediately
to `CFG.BOARD_HALF_W/H` and the yellow outline without recalibration). The backend emits
`board_outline` segments (8×3, four edges).

**This length/width is only used to draw the 3D outline; it does not enter extrinsic
solving.** The geometry actually used is the ArUco side length 0.16 m, QR/hole center
spacings (0.55/0.35 and 0.5/0.39), hole radius 0.12 m, and the ArUco ID order in the
"Board geometry" card: `board_geometry()` builds solvePnP object points from them and
`find_rectangle()` selects four hole centers using the 0.5 × 0.39 spacing. All values are
manually measured; the algorithm never infers dimensions.

`ArUco IDs` is an **ordered mapping**, not a freely sortable list: the k-th ID corresponds
to the k-th slot of `camera_detect.board_geometry()`, clockwise from board coordinates
upper-left, upper-right, lower-right, lower-left (`x_q = -1 if i%3==0 else 1`,
`y_q = 1 if i<2 else -1`). Hole centers use the same slot order, so a wrong order breaks the
marker↔hole correspondence. This board's slot layout is `[1,2;4,3]`, hence `1,2,4,3`. The
layout seen in images may be rotated by camera mounting (this dataset shows `4/3/2/1` from
upper-left to lower-right) — that is normal; solvePnP recovers board-to-camera rotation.
For a new board, use "Auto-detect ID order (from extracted images)" in stage 2: it calls
`camera_detect.auto_detect_id_order()`, enumerates all 24 permutations of the four detected
IDs, scores each by solvePnP corner reprojection RMS averaged over extracted images, fills
in the best order, and reports RMS, runner-up RMS and the separation ratio. On 25 images:
best 0.39 px, runner-up 15.7 px (~40×), result `1,2,4,3`. Correct mappings reproject
corners precisely; wrong ones misplace corners and inflate RMS. K/D and board dimensions
must be correct first; if best RMS > 1 px or separation is weak, the page asks you to check
them.

**Frame synchronization** (`bag_extract.py` + `build_scene_sync`):
- One bag pass collects all image frames and all point-cloud frames with bag receive times.
- For each cloud frame, `searchsorted` finds the nearest image receive time within the hard
  limit `PAIR_TOL_NS = 0.15 s`. An additional MAD-based filter removes outliers: dynamic
  limit = median(|Δt|) + `PAIR_ROBUST_K × MAD`, capped by the hard limit (`None` disables
  it). On this dataset the dynamic limit is capped, so no extra frames are dropped.
  Per-frame clouds and paired image indices are stored in `<bag>_frames.npz` along with
  `clock_offset_ns` (median Δt of retained frames, i.e. system clock offset),
  `median_abs_ns`, `mad_ns` and `dynamic_tol_ns`. Pairing lives in the pure function
  `pair_frames()` and is unit-tested with synthetic timestamps.
- Five sampled images and the accumulated `<bag>_cloud.npy` are kept for other stages.
- During visualization, points are projected per frame and colored from their paired
  images, then **all points go through one global depth sort**: same-pixel points form a
  camera-depth chain (`zhead`/`znext`), the front end walks the chain by intensity threshold
  and renders the merged sample. The info bar shows "frame-sync N frames / M images ·
  window Xs · median Δt Xms"; API meta `frame_stats` contains frame/image counts and
  timing, with `zbuf_scope='global'`.

**Why one global z-buffer**: a single frame is sparse (a QR cell contains a median of about
six points), so per-frame z-buffering lets scan jitter pick edge/background points and
washes black squares white. One global pass lets the stationary board consistently win
while every point still uses its own paired frame.

**Candidate chains + priority sampling**: far points at the same pixel are no longer
discarded as "uncolored"; each candidate keeps its own pixel color and depth chain. The
front end walks back by threshold (5.77 M points in one scene → ~280 k chain heads). Default
rendering samples 800 k points, prioritizing valid RGB candidates in `sync` mode so the
budget is not spent on off-board points; other points fill the remainder to preserve scene
geometry. At threshold 30, `accum` yields about 45 k colored points.

**Time-window slider delay** (front end, `sync` only): use only the last N seconds of paired
frames; maximum means all frames. Backend `build_scene_sync(..., delay=seconds)` filters on
`pc_t` end alignment; API `/api/scene?...&delay=5`, and `/api/scenes` returns
`sync_duration_s` for the slider range. `frame_stats` also includes `n_frames_all`,
`duration_s`, `used_s`, `delay_s`.

Without `<bag>_frames.npz`, `build_scene` falls back to the accumulated cloud plus one
sampled image; `USE_ZBUFFER` / `USE_BEHIND_CLEANUP` / `UV_OFFSET` still apply.

Mapping parameters live in `gui/state.py` (both schemes use one global z-buffer;
`UV_OFFSET` is applied per frame/point):
- `USE_ZBUFFER = True`: per-pixel depth chains. Every point is projected to uv with its
  camera-space depth z; same-pixel points form a near-to-far chain and each candidate keeps
  its own color. The front end picks the first candidate passing the intensity threshold,
  so low-intensity fringe points are replaced by the next valid point instead of leaving
  holes. `False` disables depth testing (causes color bleed).
- `ZBUF_DROP_MODE = 'gray'`: how occluded far points are shown. `'gray'` = neutral gray
  (default, all points remain visible); `'hide'` = the front end truly does not render them
  (moved outside the frustum, not painted background color).
- `USE_BEHIND_CLEANUP = True`: **generic behind-object color-bleed removal**. Background
  points behind a foreground object and projected onto its pixels get that object's color;
  z-buffering cannot help when a pixel has only one point. Removal requires all of:
  ① a nearer point with depth gap `> BEHIND_MIN_GAP = 2.0 m`, whose depth lies in
  `[0.4×z, z−6 m]` (excludes ghost points from other frames); ② those near points fit a
  coherent local patch (median plane residual `< BEHIND_PLANE_RESID = 0.03 m`) and the
  candidate is `> BEHIND_SAME_SURFACE_R = 0.25 m` from patch samples (same-surface guard);
  ③ the camera ray to the candidate intersects the patch within its extent
  (`BEHIND_EXTENT_M = 0.08 m`); ④ the candidate's pixel color is close to the foreground
  surface color (RGB distance `< BEHIND_COLOR_TOL = 0.12`). Search radius
  `BEHIND_RADIUS_PX = 6`, at least `BEHIND_MIN_SAMPLES = 4` near points. It does not depend
  on the calibration plane, whiteness/brightness, or ROI cropping; `False` disables it.
  **Defaults are deliberately conservative** because the offline accumulated cloud spans
  the whole bag while an image is one instant — returning echoes from other times project
  into the current image. Lowering `BEHIND_MIN_GAP` / `BEHIND_COLOR_TOL` or increasing the
  radius is possible but requires checking for false removals. The info bar shows
  "behind-object removals N"; API meta includes `n_behind_candidates`,
  `n_behind_depth_pixels`, `behind_params`. In `sync` mode the cleanup runs **after** the
  global z-buffer, using a global per-pixel minimum-depth map built from **all frames**
  (one frame rarely sees the occluder), then checks color consistency against each point's
  paired frame and restores neutral gray on wrongly colored points.
- `USE_INTENSITY_FILTER = True` with `INTENSITY_MIN_DEFAULT = 30`: **low-intensity color
  filter**, on by default. At board edges only part of the beam hits the white board; these
  fringe points have about 1/10 the intensity of board points (median 93 inside the board
  vs 7 just outside, 0–1 cm) but sit next to the board and pick up background RGB. The 3D
  page provides a toggle and a 0–120 threshold slider; the front end walks the depth chain
  and **truly skips rendering** low-intensity points so they cannot cover the replacement
  colors. **It takes effect immediately without reloading the scene** (intensity and chain
  data arrive with `/api/scene`; `rebuildRgb()` recomputes locally). Selecting "hide" also
  stops rendering all non-winning points. At threshold 30 only about 7% of inside-board dark
  points (real QR/hole features) are affected while ~80% of fringe points are removed;
  threshold 10 is more conservative. The info bar shows "low-intensity removals N".
- `USE_ROI_CROP = False`: use the full point cloud (4.6–5.8 M points per scene), not the
  calibration ROI. `True` restricts to the ROI.
- `USE_BOARD_FILTER = False`: no board-plane filtering. `True` keeps only board points
  (using `BOARD_PLANE_TH = 0.06`, `BOARD_MARGIN` and a plane fit through four centers).
- `DEFAULT_MAX_POINTS = 800000`: raw clouds are too large for WebGL, so rendering is sampled.
  800 k matches the visualization report; override with `?max_points=400000` (faster but
  visibly sparser colors). `accum` samples uniformly over time; `sync` prioritizes valid RGB
  points as described.
- `RGB_OUTSIDE_COLOR = (0.30, 0.30, 0.30)`: neutral gray for points projected outside the
  image or dropped by the depth test (visible, not hidden).

**Manual UV offset**: the 3D page's "UV offset (pixel fine-tune)" has `du` (horizontal) and
`dv` (vertical) inputs. "Apply offset" recolors **in place without resetting the camera**;
"Reset" restores zero. Semantics match the live node's `UV_OFFSET`. The info/title bar shows
the current offset, and URLs can specify it: `?view=rgb&bag=...&du=10&dv=-5`; the API also
accepts `&du=&dv=`.

The left panel selects scenes, switches views, toggles helpers, changes point size and resets
the camera. Direct URL: `http://127.0.0.1:5089/view3d?view=rgb&bag=rosbag2_2026_11_17-17_28_52`.
Three.js is vendored in `web_3d/vendor/` for **offline use**. The 3D view refreshes
automatically when calibration results change.

### 4. Static visualization images (stage 3 sub-tab)

Open "Validation → Visualization image output", select scenes and click "Generate current
scene" or "Generate all". `gui/viz_report.py` writes one 2×2 composite per bag to
`output/viz_report/viz_<bag>.png` (neighboring `.json` records RMS, colored point count and
removal count):

| Quadrant | Contents |
|---|---|
| Upper left | LiDAR points projected onto the board-local (u,v) plane: green board/hole outlines, per-hole pixel and millimeter errors, plane-fit error |
| Upper right | Points near the board projected obliquely through the extrinsic (intensity colored), green frame/circles plus magenta projected centers |
| Lower left | **RGB mapping**: all points projected and colored with a per-pixel z-buffer; **low-intensity filtering on by default at threshold 30**, removing fringe points that pick up background RGB; threshold adjustable or disabled on the page |
| Lower right | Reprojection overlay on the original image (green circles = camera centers, red crosses = projected centers, yellow lines = errors) |

APIs: `POST /api/viz_report` (`bag` or `all`, `use_intensity`, `intensity_min`),
`GET /api/viz_report_status`, `GET /api/viz_report_list`, `GET /api/viz_image/<file>`.

Reprojection overlays in stage 2 (`output/overlay_*.png`) come from
`validate.py:draw_overlay()`: only bright points inside that scene's ROI are projected onto
the original image (falling back to a center bounding box / all bright points when no ROI
exists). Coloring stays as before — camera-depth mapping (near blue, far red, G = 128),
opaque overlay; green circles = detected camera centers, magenta crosses = projected LiDAR
centers under the joint extrinsic, yellow lines = errors. Selection ranges are never
hardcoded; generating five scenes takes about 3–4 s and the image list refreshes afterward.

### 5. Step-by-step CLI / Open3D

```bash
python bag_extract.py        # 1: extract image frames + accumulated cloud -> data/calib_extract/
python auto_config.py        # 2: fully automatic multi-scene calibration -> config/calibration_auto.json
python validate.py           # 3: reprojection error + 2D overlays -> output/overlay_*.png
python validate_open3d.py    # 4: interactive Open3D check (keys 1/2/3 switch intensity/RGB/height)
```

## Current result (five-scene joint calibration)

- **20** center pairs, joint RMSE **5.69 mm**, reprojection pixel RMS **1.01 px**, 3D RMS
  **5.69 mm**.
- `T_cam_lidar` (`config/calibration.json`):

```
[[-0.0169 -0.9999 -0.0001 -0.0717]
 [ 0.4029 -0.0067 -0.9152 -0.1152]
 [ 0.9151 -0.0155  0.4029 -0.0445]
 [ 0.      0.      0.      1.    ]]
```

## File structure

```
offline_calib_ros2/
├── config.py                # unified configuration: paths, persistence, targets and board geometry
├── detectors/               # unified detection contract: base.py (protocol/registry) + circle_aruco.py + chessboard.py + ring_detect.py (method C) / high_reflect_ring.py
├── scene_model.py           # unified Scene model (bidirectionally compatible with calibration.json scenes)
├── config/
│   ├── targets/             # target definitions: circle_aruco.json / chessboard.json / high_reflect_ring.json
│   ├── intrinsics.json      # camera intrinsics: stage 1 result (single source)
│   ├── calibration.json     # official extrinsics, read by GUI / validation / live node
│   ├── calibration_auto.json# raw CLI automatic calibration output (does not overwrite calibration.json)
│   ├── calibration_chessboard.json # method B extrinsic result
│   ├── calibration_before_chessboard.json # automatic backup before adopting method B
│   ├── settings.json        # bag root / topics + method A (top-level intrinsics/geometry/roi_db) + method B (method_b)
│   ├── quality_report.json  # view coverage / residual bias / extrinsic uncertainty
│   └── example_config       # empty placeholder (kept, not used at runtime)
├── data/
│   ├── rosbag2/             # rosbag2 directories (db3 + metadata.yaml), root configurable in GUI
│   ├── calib_extract/       # extracted image frames + accumulated cloud + per-frame sync data
│   └── calib_imgs/ calib_marked/  # checkerboard images captured/annotated for intrinsics
├── output/
│   ├── overlay_*.png        # reprojection validation images
│   ├── viz_report/          # stage 3 2×2 composites + statistics JSON
│   └── intrinsic_preview/   # annotated checkerboard corners
├── bag_extract.py           # rosbag2 extraction: images + accumulated cloud + frame pairs
├── chessboard_calib.py      # checkerboard intrinsics (folder / multi-bag) + detect_board_pose()
├── chessboard_extrinsic.py  # method B: plane-constrained extrinsic solver
├── camera_detect.py         # ArUco solvePnP (with distortion) -> camera/pixel hole centers
├── lidar_detect.py          # plane fit + boundary points + RANSAC circles -> four hole centers
├── calibrate.py             # center correspondence + rigid SVD
├── auto_config.py           # automatic config extraction + multi-scene joint calibration
├── validate.py              # reprojection error + 2D overlays (distort/project)
├── validate_open3d.py       # Open3D desktop validation (frustum/centers/error lines/RGB)
├── calib_gui.py             # GUI entry point (Flask, 5089): register blueprints + start
├── gui/
│   ├── index.html           # browser main page (embedded CSS/JS)
│   ├── acquire.py           # stage 0 acquisition APIs (topics / record / chessboard / stop / logs)
│   ├── basic.py             # basic configuration / bag list APIs
│   ├── intrinsic.py         # checkerboard intrinsic calibration APIs
│   ├── extrinsic.py         # extraction / ROI confirmation / method A calibration / results
│   ├── chessboard_ext.py    # method B APIs: pick plane / image corners / scenes / solve / adopt
│   ├── ring_ext.py          # method C high-reflect ring detection preview APIs (experimental)
│   ├── scene_builder.py     # point coloring, z-buffer, behind-object cleanup, helper geometry
│   ├── scene.py             # 3D pages and /api/scene
│   ├── viz_report.py        # stage 3 static image generation and APIs
│   └── state.py             # shared constants, job state, configuration sync
├── web_3d/                  # index.html (visualization) / quality.html (quality pose view) / roi.html (hole ROI) / chessboard_pick.html (method B) + vendor/
├── run_all.py               # one-command CLI (delegates to calibration_pipeline)
├── calibration_pipeline.py  # shared GUI/CLI flow: scene resolution, config application, calibration, overlays
├── calibration_quality.py   # quality diagnostics: coverage, bias, bootstrap uncertainty
├── scripts/
│   ├── view3d_server.py     # standalone 3D service (GUI has 3D built in; usually unnecessary)
│   ├── ros2_colorize_cloud.py  # live node: image + cloud -> RGB-colored cloud
│   ├── record_bag.py        # ROS2 bag recording wrapper (ros2 bag record, sqlite3)
│   ├── collect_calib_img.py # checkerboard collection: live topic / bag / image folder
│   ├── calib.py             # (optional) checkerboard intrinsics -> config/intrinsics.json
│   └── test_view.py         # OpenCV display test window
```

## Automatic ROI

The board is the "densest bright cluster in front of the LiDAR": high-intensity points
(int > 60) plus a distance filter → 3D voxel density peak locates the board center → strict
plane fitting around the peak gives the normal. The normal is not assumed to face +x: its
largest component is flipped positive (this dataset measures about `[0.08, 0.93, -0.36]`,
board facing +y); the empirical offset is only applied for x-facing boards, otherwise the
fitted board center is used directly. The key is passing `plane_hint=(center, normal)` to
`lidar_detect.detect()` so its ROI-edge-sensitive internal plane fit is skipped. A
human-confirmed ROI overrides the automatic box and the normal is refit on bright points
inside it. The four holes have no IDs and the rectangle has a 180° symmetry: single-scene
RMSE can look similar while extrinsics are opposite, so `auto_calibrate()` enumerates all
low-residual correspondences and selects by **multi-scene extrinsic consistency**, avoiding
inflated joint RMSE. Current joint RMSE on five scenes with confirmed ROIs is about 4.65 mm.

### Quality diagnostics

RMSE alone cannot tell whether a result is trustworthy. After every calibration,
`calibration_quality.py` writes `config/quality_report.json` (the GUI result card also shows
a summary) with three groups of metrics:

- **View coverage**: pairwise angles and isotropy of board normals across scenes. A minimum
  angle below 15° couples rotation and translation and makes extrinsics degenerate; the
  current five views span only 3.8°–26.4° and are flagged as degenerate. Capture scenes with
  clearly different board orientations before recalibrating.
- **Residual bias**: ratio of mean residual to random noise; significantly nonzero indicates
  systematic error in center extraction, time synchronization or the distortion model.
- **Extrinsic uncertainty**: bootstrap standard deviations of translation and rotation;
  warnings above 10 mm or 1°.

The overall verdict is `good` / `warning` / `poor`. The CLI prints a summary; the GUI shows
a one-line brief in the "Extrinsic result" card and the full report in the
**Validation → Quality diagnostics** tab.

That tab embeds a 3D scene fed by `/api/quality_poses`, showing each bag's board pose:

- **LiDAR / camera frame toggle**: camera-frame normals match the report; LiDAR-frame normals
  are rotated by `R_cam_lidarᵀ`, so pairwise angles are identical in both views.
  Both views draw **two coordinate frames** (LiDAR XYZ and camera XYZ; X red / Y green / Z blue,
  blue LIDAR label / amber CAMERA label), with the other frame rotated by the extrinsic.
  The LiDAR view additionally shows the camera frustum; the camera view omits a LiDAR frustum
  (LiDAR FOV is not defined by camera intrinsics). Toggle both frames with the **Axes** button.
- **Color** encodes each board's minimum angle to any other view (red &lt;15° degenerate,
  amber 15–25°, green ≥25°).
- The **normal-density sphere** places all normals at one origin — a tight bundle means
  degenerate coverage. "Error lines ×20" magnifies the discrepancy between each detected
  center and the point back-projected from the other sensor.
- Without WebGL it falls back to a Canvas 2D orthographic projection (top XY / side XZ);
  metrics, scene list and angle table remain usable.

## Live colorized point-cloud node

```bash
source /opt/ros/humble/setup.bash
python3 scripts/ros2_colorize_cloud.py
```

- Subscribes to `/business_vis_image_raw` + `/points2`, paired with
  `ApproximateTimeSynchronizer` (slop 0.05 s).
- Loads extrinsics/intrinsics from `config/calibration.json` and `config/intrinsics.json`
  (or GUI-saved K/D in `settings.json`) at startup; built-in values are used only when the
  files are missing. If the robot publishes camera_info, set `CAM_INFO_TOPIC` to override.
- Publishes `/colored_cloud` (packed-float rgb field); select **RGB8** as the RViz Color
  Transformer.
- `USE_ZBUFFER=True` by default (occlusion removal, preventing background from being painted
  in front of the board).
- First frame and every 100 frames print a diagnostics line: encoding/resolution/intrinsic
  source/timestamp gap/projection coverage. `SAVE_DEBUG_FRAMES=True` stores source PNGs and
  colored PLYs for offline checking.
- `UV_OFFSET=(du,dv)` is a pixel fine-tune switch used only to validate the hypothesis that
  a full-circle color bleed means a systematic offset.

## Dependencies

`numpy scipy opencv-python pyyaml open3d flask rosbags`; versions are listed in
`requirements.txt`. Reading/writing `.db3` uses `rosbags` in pure Python — **no ROS
environment required**. Only live acquisition and the live node need
`rclpy/sensor_msgs/cv_bridge/message_filters` and a sourced ROS 2 installation.

## Data acquisition (GUI stage 0 / standalone CLI scripts)

Both scripts live in `scripts/`. They run standalone or are wrapped by GUI stage 0: the GUI
collects topics, starts/stops background subprocesses and polls logs; the actual ROS 2
subscription, QoS matching, bag writing and OpenCV preview happen inside the scripts (the
GUI itself does not need `rclpy`). Offline calibration remains fully ROS-independent.

Stage 0 APIs: `POST /api/acquire/topics`, `/api/acquire/record`, `/api/acquire/chessboard`,
`/api/acquire/stop`, `GET /api/acquire/status`. Execution can be local (optionally sourcing
setup.bash first) or over SSH to a remote ROS 2 host (remote script directory defaults to
`~/offline_calib_ros2/scripts`).

### 1. Record a camera–LiDAR bag: `scripts/record_bag.py`

Wraps the official `ros2 bag record` command rather than reimplementing subscriptions in
Python. Image and cloud topics are required; extra topics can be appended; camera_info and
tf/tf_static can be included. Output is forced to `sqlite3`, producing `.db3` +
`metadata.yaml` ready to drop into `data/rosbag2/`.

```bash
python scripts/record_bag.py --list-topics

python3 scripts/record_bag.py \
    --image-topic /business_vis_image_raw \
    --cloud-topic /points2 \
    --with-camera-info --with-tf \
    --extra-topic /vlm_obstacle_detections \
    --output calib_20261125

python scripts/record_bag.py --image-topic /img --cloud-topic /pts --dry-run
```

Common flags: `--duration N` stops after N seconds, `--ros-setup /opt/ros/humble/setup.bash`
sources in a non-interactive shell, `--ssh user@robot` controls a remote capture machine.
In Windows Git Bash, prefix `/topic` arguments with `MSYS_NO_PATHCONV=1` so they are not
rewritten as drive paths.

### 2. Collect checkerboard images: `scripts/collect_calib_img.py`

Three sources, all with corner detection, angle filtering and saving:

```bash
python3 scripts/collect_calib_img.py --source topic --image-topic /business_vis_image_raw --max-images 30
python scripts/collect_calib_img.py --source bag --bag rosbag2_2026_11_17-17_28_52
python scripts/collect_calib_img.py --source folder --folder data/calib_imgs
```

Results go to `data/calib_imgs/calib_NNN.png`, `data/calib_marked/mark_NNN.png` and
`data/calib_imgs/collection_info.json`. Numbering continues from existing files by default
(never overwriting); `--no-window` disables the preview window and `--overwrite` restarts
from 000.

## Intrinsic calibration (optional)

Stage 1 in the GUI is recommended, or `python chessboard_calib.py --folder data/calib_imgs`.
`scripts/calib.py` also works: collect images with `python3 scripts/collect_calib_img.py`
into `data/calib_imgs/`, then run `python scripts/calib.py` to produce
`config/intrinsics.json`. Board parameters are 7×4 inner corners and 0.08 m squares,
adjustable in stage 1 or through each script's arguments.
