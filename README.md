# ROS2 环境相机-雷达离线标定与可视化

[English version](README_EN.md)

本机无 ROS2 GUI 环境时，用纯 Python 读取 ROS2 rosbag2（db3），实现棋盘格相机内参标定、
圆孔检测 + SVD 外参求解、Open3D / 2D 校验、RGB 彩色点云可视化，以及真机彩色点云节点。

GUI 顶部「流水线」下拉栏切换两套**相互独立**的功能，默认显示「相机-雷达标定」：

- **相机-雷达标定**：完整的四阶段流水线（数据采集 → 内参 → 外参 → 可视化检验），
  用 rosbag2 图像 + 点云求 `T_cam_lidar`（方法 A/B/C）。
- **手眼标定（实验）**：独立的三阶段流水线（话题配置/采集 → 抽取·检测·AX=XB 求解 → 结果检验），
  从真实 rosbag 抽取相机图像与机器人末端位姿，相机侧 solvePnP 检测靶标后求
  `T_gripper_cam`（eye-in-hand）或 `T_base_cam`（eye-to-hand）。话题配置独立存放，
  当前话题为占位符，需按实际 bag 填写。

## 目录结构

```
offline_calib_ros2/
├── config/     # 配置与结果：intrinsics.json / calibration.json / settings.json / hand_eye.json / targets/
├── data/       # 数据：rosbag2/ / calib_extract/ / calib_imgs/ / calib_marked/ / hand_eye/
├── output/     # 派生输出：overlay_*.png / viz_report/ / intrinsic_preview/ / debug 图
├── web_3d/     # 3D 前端
├── gui/        # Flask GUI：路由、场景构建、前端单页与共享状态
├── detectors/  # 统一检测器契约：每种靶标一个 detect(scene, target, cfg) 实现
├── scripts/    # 采集脚本（GUI 阶段⓪调用）+ 真机节点、独立 3D 服务、辅助脚本
├── hand_eye.py            # AX=XB 求解器（Park-Martin 旋转 + 平移最小二乘 + SE(3) 精修）
├── hand_eye_extract.py    # 手眼 bag 抽取：图像 + 末端位姿 + 帧配对
├── hand_eye_pipeline.py   # 手眼流水线：相机侧检测 → 求解 → 独立结果文件
└── *.py                   # 标定流水线脚本与 GUI 入口 calib_gui.py（scene_model.py 为统一场景模型）
```

`config/settings.json` 持久化所有可在 GUI 修改的配置：bag 根目录、话题确认的图像/点云话题，
以及按方法分开保存的两组配置——**方法 A** 用顶层的 `intrinsics`(K/D)、`geometry`、`roi_db`；
**方法 B** 用独立的 `method_b` 区块（自己的 K/D + 棋盘格规格 `pattern`/`square_m`），
两者互不覆盖。方法 B 未保存时取其所属内参文件 `intrinsics.json` 的初值，保存后以 `method_b` 为准。
`calibration.json`（外参）与 `intrinsics.json`（内参）
也统一放在 `config/`，GUI 校验和真机节点都从这里读取。

**靶标定义**（`config/targets/*.json`）声明每种靶标的类型、特征点布局与默认几何：
`circle_aruco.json`（四圆孔 + ArUco，圆心配对）与 `chessboard.json`（棋盘格，平面配准）。
当前靶标由 `settings.json` 的 `target_id` 选择，API：`GET/POST /api/targets`。
切换靶标会清除 `geometry` 实测覆盖（那是旧靶标专属），改用新靶标默认几何。
检测层通过 `detectors/` 的统一契约 `detect(scene, target, cfg) → Detection` 分派，
已注册类型见 `GET /api/detectors`；新增靶标只需注册一个 Detector，无需改流水线。
场景在内存中用统一的 `Scene` 模型（`scene_model.py`），其输出与 `calibration.json`
的 scenes 字段逐项兼容，质量诊断、三维视图与叠加图均可直接消费。

## 开源发布与首次运行

本仓库以 MIT 许可证发布（见 `LICENSE`）。为保护传感器标定参数与私有数据，以下路径已由
`.gitignore` 排除，不会进入版本库：`config/*.json`、`data/`、`output/`、`dog2_data/`。
仓库只保留两份**脱敏模板**：`config/settings.example.json` 和 `config/intrinsics.example.json`。

首次克隆后按以下顺序准备（示例值不能用于真实标定）：

```bash
python -m pip install -r requirements.txt
cp config/intrinsics.example.json config/intrinsics.json   # 占位内参，保证程序可启动
cp config/settings.example.json  config/settings.json      # 占位话题/几何
python calib_gui.py                                        # 打开 GUI，按①②③步完成标定
```

真正的内参必须由第①步棋盘格标定生成并覆盖 `config/intrinsics.json`；`settings.json` 中的
话题、ROI、绝对 bag 路径等会在 GUI 里确认后自动写入。请勿把真实的 K/D、话题名、
绝对路径或 rosbag 数据提交到公开仓库。依赖文件 `requirements.txt` 为规范入口，
旧名 `requirement.txt` 保留兼容，两处需同步修改。

**运行单元测试**（核心算法用合成数据，无需 bag 或相机）：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

覆盖板几何槽位、ArUco ID 顺序枚举识别（含噪声）、棋盘格平面外参求解精度与退化检测；
CI 在 push/PR 时自动运行。

## 约定

- 外参方向 `p_cam = T_cam_lidar · p_lidar`（相机←雷达）。
- bag 读取用 `rosbags.rosbag2.Reader` + `deserialize_cdr`，纯 Python，无需 ROS 环境；
  图像话题默认 `/business_vis_image_raw`，点云话题默认 `/points2`（Livox，point_step=26）。
  抽取前请在「选择 Bag 场景 → 话题确认」扫描选中 bag（列出话题类型与消息数），人工确认
  图像/点云话题，确认值写入 `settings.json`。抽取时逐个 bag 校验话题确实存在，
  不匹配就给出候选并拒绝启动，**不再静默改用其它话题**（命令行批处理仍保留唯一候选兜底）。
- 内参唯一来源是 `config/intrinsics.json`（流水线第①步棋盘格标定结果）：当前 K fx≈331.6/fy≈331.0、
  cx≈322.1/cy≈255.5，D≈[0.083, -0.109, -0.0008, 0.0020, 0.045]。畸变参与全程按
  plumb_bob 处理（solvePnP / 投影 / RGB 映射均带畸变），不能按 D=0 处理。
  重新运行第①步标定并「应用内参」即更新此文件；GUI 里改的 K/D 另存于 `settings.json`。
- 标定板：白板 + 4 个 ArUco（DICT_6X6_250，id 1/2/4/3）+ 4 个镂空圆孔。
  孔在点云中是**边界圆弧**（不是高反圆环），故用边界点 + RANSAC 圆检测。

## 相机内参标定（流水线第①步）

独立模块 `chessboard_calib.py`，也可命令行单独运行：

```bash
python chessboard_calib.py --folder data/calib_imgs             # 用图片文件夹
python chessboard_calib.py --bag rosbag2_2026_11_17-17_28_52  # 用 1 个 rosbag2 的图像话题
python chessboard_calib.py --bag bag1 bag2 bag3               # 多个 bag 的图像合并标定（视角更丰富）
python chessboard_calib.py --bag bag1 bag2 --bag-root D:\data\rosbag2  # 指定 bag 加载根目录
python chessboard_calib.py --folder data/calib_imgs --cols 7 --rows 4 --square 0.08
python chessboard_calib.py --folder data/calib_imgs --auto-select        # 自动剔除质量差的图
```

- **bag 加载根目录按作用域隔离**：五个作用域各自独立，互不同步——相机内参 `intrinsic`、
  外参方法 `a`/`b`/`c`、手眼 `hand_eye`。抽取数据目录同样按方法隔离（A 沿用 `data/calib_extract/`，
  B/C 用 `data/calib_extract_b/`、`data/calib_extract_c/`，手眼用 `data/hand_eye/`）。
  GUI 各卡片的「Bag 加载根目录」填绝对路径点「应用」即切换本作用域，选中文件夹也自动应用；
  切换外参方法会自动切到该方法自己的路径与 bag 列表。配置持久化到 `config/settings.json` 的
  `bag_roots` 映射（旧版顶层 `bag_root` 会自动迁移为各作用域初值），重启后恢复。
  API：`GET /api/scope_paths`、`GET/POST /api/bag_root?scope=<scope>`、`GET /api/bags?scope=<scope>`。
- **bag 可多选**：GUI 第①步「来自 Bag 包（可多选）」勾选多个 bag（全选/全不选/刷新），
  后端把各包图像话题的帧按比例合并（`load_from_bags`，每包保底 16 帧、总数受预算约束，
  name 带包名前缀），统一做棋盘格角点检测与标定；多包视角更多样、畸变更可观测。
- 输入：`--folder`（png/jpg/bmp/tif）或 `--bag`（读图像话题，可多个）；**选图方式二选一**：
  - 手动（默认）：按文件名/帧序均匀抽样 ≤`--max-images` 张；
  - 自动（`--auto-select` 或 GUI 切换）：用**全部候选图**（不提前截断），按每帧重投影误差
    迭代剔除离群帧，取 RMS 最小的子集。判据：误差 > 2×中位数 **且** 超过阈值
    （命令行固定 1.5px / GUI 可调 `auto_err_px`），至少保留一半候选图防过拟合；
    结果额外给出 `n_candidates / n_rejected / rejected / history`（每轮用图数与 RMS）。
- 棋盘格参数：`--cols/--rows` 是**内角点数**（OpenCV 惯例，比方格数少 1），`--square` 是方格边长 (m)。
- **注意**：RMS 最低不等于内参最准。过度剔除会过拟合、使焦距偏离真值；默认 1.5px 是保守值，
  请按相机分辨率与图像质量调节，并结合视角分布判断。
- 输出：`config/intrinsics.json`（K/D/尺寸/RMS/每帧误差/来源）+ `output/intrinsic_preview/*.jpg`（角点标注预览）。
- 视角多样性：检出棋盘的姿态角标准差过小时页面会提示补拍（畸变分量需要多视角才可观测）。
- 结果经 GUI「应用到外参标定」或直接写进第②步 K/D，即作为 `intrinsics_override` 传给外参标定。
- 验证：用 `data/calib_imgs/` 30 张图标定 RMS≈0.171px、fx≈331.6（结果见 `config/intrinsics.json`）。

## 快速开始

### 1. 图形界面（推荐）——数据采集 + 三步标定流水线

```bash
python calib_gui.py          # 浏览器打开 http://127.0.0.1:5089
```

GUI 顶部是完整的标定流水线，按步骤从左到右执行：

| 步骤 | 页面 | 做什么 |
|---|---|---|
| **⓪ 数据采集** | stage 0 | 发现 ROS2 话题；必填图像/点云话题录制 bag（可追加话题、camera_info、tf）；棋盘格采集支持实时话题 / bag / 图片文件夹。后台调用 `scripts/record_bag.py` 与 `scripts/collect_calib_img.py`，日志实时显示，结束后自动刷新后续阶段的 bag/图片来源 |
| **① 相机内参标定** | stage 1 | 先设「Bag 加载根目录」（`intrinsic` 作用域，与外参/手眼完全独立，绝对路径可持久化）；棋盘格图像 → 张氏标定得到 K/D（输入可为**多个 rosbag2** 或图片文件夹）；选图可切「手动指定数量 / 自动剔除质量差图像」；结果保存到 `config/intrinsics.json`，点「应用到外参标定」即填入第②步并持久化 |
| **② 相机-雷达外参标定** | stage 2 | bag 根目录与抽取数据**按当前方法 A/B/C 各自独享**，切换方法自动加载该方法自己的路径与 bag 列表；勾选 bag → **话题确认**（扫描实际话题、人工确认/调整图像与点云话题，可「采用推荐」）→「自动提取配置」→「抽取数据」→（可选）**雷达 ROI 确认** →「开始标定」→ 看外参矩阵/RMSE/叠加图。进入本页时自动扫描当前选中 bag 的话题；抽取前逐个校验话题，不匹配会提示候选并拒绝启动。抽取日志逐包显示话题/帧数并给出「成功 N/M」汇总，结束后自动刷新「已抽取」徽标（抽查图 / 累计点云 / 帧同步数据任一存在即视为已抽取） |
| **③ 可视化检验** | stage 3 | **质量诊断**（多场景标定板位姿三维视图：雷达系/相机系、法向分布球、误差连线）+ 交互式 3D（几何校验 / RGB 彩色点云 / 相机视角 / 逐帧同步 / 拖动时间窗口）+ **可视化图片输出**（四象限复合图，含低强度过滤的 RGB 映射）+ 重投影叠加图 |

所有本地数据路径输入框（bag 根目录 ×3、棋盘格图片文件夹 ×2）旁都有「选择…」按钮，
打开统一弹窗浏览磁盘：从盘符逐级进入、双击子目录、点选当前目录后确认即回填；
后端 `/api/fs/browse` 只读浏览，不会修改文件系统。

阶段②左侧先用公共卡片「数据准备 · 选择 Bag 场景」配置 bag 根目录、确认图像/点云话题并抽取数据，
再通过「外参标定方法」下拉栏切换到各自的配置面板（ROI 只在 A、棋盘格规格只在 B、高反环检测在 C）。
右侧运行日志 / 标定结果 / 重投影叠加图为各方法共用。外参标定方法结果分开保存、互不覆盖：
- **方法 A（默认，圆孔板）**：ArUco + 4 圆孔圆心点对点 SVD，全自动，精度最高（当前 4.65mm / 0.48px）。
  「雷达 ROI 确认」是给它提供人工初始框的可选辅助，不改变算法，不是另一个独立方法。
- **方法 B（棋盘格平面，备选）**：图像自动检测棋盘格角点 `solvePnP` 得到 board 平面位姿
  （`chessboard_calib.detect_board_pose()`），点云在专用 3D 页 `/view_chessboard3d` 上**人工点选板面**、
  球邻域 PCA 拟合平面法向（`api/cb_ext/pick_plane`），多视角「平面对平面」配准
  （`chessboard_extrinsic.solve_extrinsic()`：Kabsch 旋转初值 + scipy 点到平面距离最小二乘），
  保存 `config/calibration_chessboard.json`。不依赖圆孔/RANSAC，适合圆孔检测失败的场景。
  用法：在方法 B 面板填自己的 K/D 与棋盘格规格 → 点「保存配置」（写入 `settings.json:
  method_b`，与方法 A 隔离；未保存时取 `intrinsics.json` 初值）→ 点「打开 3D 点选板面」
  （自动预选上面勾选的第一个 bag，角点检测读方法 B 自己的配置）→ 左键点板面 → 确认图像角点
  →「添加此视角」；
  **至少 3 个板面朝向不同的视角**（全同朝向会提示绕法向旋转不可观），点「联合求解外参」。
  求解后可点「采用为正式外参」写入 `calibration.json`（原文件自动备份为
  `calibration_before_chessboard.json`），使 3D 可视化 / RGB 映射等下游立即生效。
  数学已用合成数据验证（2mm 噪声下旋转误差 0.1°、平移 2.7mm）。
- **方法 C（高反圆环，实验性）**：相机侧与方法 A 相同（ArUco → 圆心），
  雷达侧从点云强度提取高反圆环（Otsu 128 bin + 前景 15 分位 + 相对高位取最大 →
  体素保留最高强度点 → 欧氏聚类 → Huber IRLS 圆拟合 → 0.5×0.4m 矩形几何筛选），
  移植自 FAST-Calib2。当前只提供**检测预览**（`/api/ring_ext/detect`），不做外参求解；
  算法链路已用合成高反环点云验证（圆心恢复误差 <1mm），但强度阈值/聚类参数需真实
  高反环板数据标定，当前镂空圆孔板数据不适用。
  靶标定义在 `config/targets/high_reflect_ring.json`（只读默认模板）；方法 C 面板分三张独立卡片：
  「标定板规格」（圆心距/环半径/ArUco 边长/QR 距/ID 顺序）、「强度 / 聚类 / 圆拟合参数」（全部 11 项）、
  「检测预览」。规格与检测参数各有独立的「保存」和「恢复默认」按钮，分别写入
  `settings.json: method_c.geometry` 与 `method_c.detection`（独立覆盖层，不改靶标文件、与方法 A/B 隔离）；
  恢复某张卡只清对应子块，不影响另一张卡的人工确认值。「检测预览」按当前表单值即时检测，
  不必重启服务。强度阈值/聚类参数需用真实高反环板数据人工确认。

### 手眼标定（真实 bag 驱动的独立流水线）

顶部流水线切换到「手眼标定（实验）」进入三阶段页面，与相机-雷达流水线并列且完全隔离：

- **⓪ 话题配置 / 采集**：`config/hand_eye.example.json` 是只读模板，`config/hand_eye.json`
  是人工确认的覆盖层；图像话题、位姿话题、pose_type（`tf` / `pose`）、基座/末端 frame、
  camera_info 话题均在此配置。默认话题为 `/PLACEHOLDER/...` 占位符，GUI 会明确提示替换，
  不会被静默兜底。支持在线发现 ROS2 话题、检查 bag 内话题并一键填入候选、`ros2 bag record`
  后台录制（sqlite3，兼容离线抽取）。页面布局与相机-雷达阶段⓪一致：左侧话题发现 / 录制 / bag 确认，
  右侧录制日志（460px）。
- **① 抽取 · 检测 · AX=XB 求解**（同一页完成）：数据准备卡片沿用相机-雷达阶段②
  「数据准备 · 选择 Bag 场景」样式——bag 根目录配置、多选 bag 列表（已抽取 / 未抽取标记）、
  话题确认框（扫描实际话题、采用推荐、确认保存到 `config/hand_eye.json`），可勾选多个 bag 批量抽取。
  `hand_eye_extract.py` 用 rosbags 读真实 bag，
  以 bag 接收时间把图像帧与末端位姿帧配对（容差可配），输出 `data/hand_eye/<bag>_hand_eye.npz`
  和逐帧 PNG；相机侧复用带畸变内参做棋盘格 / ArUco solvePnP，得到 `T_cam_target`；
  随后 eye-in-hand 求 `T_gripper_cam`，eye-to-hand 求 `T_base_cam`。
  Park-Martin 四元数线性解（旋转）→ 线性最小二乘（平移）→ scipy SE(3) 非线性精修；
  旋转轴近似共线时给出不可观测警告，可按最小运动量剔除静止帧。抽取与求解日志统一显示在同一个「运行日志」中。
- **② 结果检验**：展示 X 矩阵、相对运动对数、重投影误差中位、旋转/平移残差与退化诊断，
  结果单独写入 `config/hand_eye_result.json`，不写 `calibration.json`。

验证入口：无机械臂数据时可在阶段①展开「合成演示 / 手动位姿」，用已知真值检查求解链路；
合成/手动求解只做数学验证，不写结果文件。合成数据无噪声两种形态误差为 0，0.5mm 噪声下
旋转误差 <0.1°、平移 <0.4mm（`tests/test_hand_eye.py` / `test_hand_eye_bag.py`）。

`joint_states` + 正运动学（URDF/FK）尚未接入：如需从关节角反算末端位姿，请先在机器人侧发布
末端 TF 或 PoseStamped，再配置 `pose_type=tf` / `pose`。真实精度需用机械臂数据确认。

**API**：`GET/POST /api/hand_eye/config`、`POST /api/hand_eye/topics`、
`GET /api/hand_eye/bags`、`POST /api/hand_eye/bag_topics`、
`POST /api/hand_eye/record` + `/record/status` + `/record/stop`、
`POST /api/hand_eye/extract`、`POST /api/hand_eye/solve_bag`、`GET /api/hand_eye/result`；
另有 `POST /api/hand_eye/demo`、`/api/hand_eye/solve` 用于无数据验证。

- 第①步棋盘格默认 **7×4 内角点、方格 0.08m**（与 `scripts/collect_calib_img.py`、
  `chessboard_calib.py` 的默认值一致），可在页面按实物修改；标定为标准张氏方法
  （`cv2.findChessboardCorners` + `cornerSubPix` + `calibrateCamera`），带视角多样性提示。
- 第①步标定的结果写入 `config/intrinsics.json`，第②步 K/D 默认取自它；「自动提取配置」
  也读这份结果，点「应用内参」后外参标定立即使用新值。在 GUI 里改的 K/D、标定板几何、
  确认的 ROI、图像/点云话题会写入 `config/settings.json`，重启后自动加载。
- **抽取话题人工确认（第②步「1 选择 Bag 场景」卡片内）**：进入该页会按当前勾选的 bag
  自动扫描话题（只读元数据，列出话题类型/消息数/出现在几个 bag），并给出唯一候选的
  「采用推荐话题」按钮。图像/点云话题必须人工点「确认话题并保存」才生效；
  「抽取数据」时后端逐个 bag 校验这两个话题真实存在，不存在则返回候选并拒绝启动。
  扫描接口 `POST /api/bag_topics`（`bags`、`bag_root` 可选），话题确认写入
  `POST /api/config` 的 `IMG_TOPIC`/`PC_TOPIC`。
- **雷达 ROI 人工确认（第②步「4 雷达 ROI 确认」卡片）**：相机侧 ArUco 检测直接调库；
  雷达 ROI 由 `auto_roi` 密度峰值 + 平面法向框定（法向可取任意主轴，不假设朝 +x），
  换场景仍可能框偏或内点不足。自动失败时不再中断预览：`roi_seed()` 用高反密度峰值邻域的
  分位数包围盒给出板大小的**人工初始框**，3D 框选照常打开（`auto_ok=false`），用户调整后确认即可。
  该卡片对选中的 bag 点「生成 ROI 预览（3D 框选）」后弹出**全屏 3D 点云框选视图**
  （`web_3d/roi.html`，路由 `/roi3d`）：鼠标拖动旋转/滚轮缩放/右键平移，
  黄色半透明盒=当前 ROI（6 个滑块实时调整，可看到 z 范围）、洋红框=自动粗框/人工初始框、
  绿球=检测到的 4 个圆孔中心（检测失败时显示「检测失败（手动调整）」）、灰白点=高反点云。
  让黄框套住白板、绿球落在 4 个孔上，点「应用此 ROI 到主页面」即写回输入框并自动确认；
  也可直接在卡片里编辑 6 个数（xmin,xmax,ymin,ymax,zmin,zmax）。2D 俯视叠加图为可折叠备选项。
  标定时 `auto_calibrate(roi_db=...)` 对已确认的 bag 直接用手调框，并在框内高反点上重拟合平面
  （`roi_source=user-confirmed`）；**即使 `auto_roi` 失败也可用确认框继续标定**，未确认的 bag 走自动。
  API：`/api/roi_preview?bag=...`（返回 `roi`/`auto_ok`/`auto_reason`/`roi_info`、孔心、2D 图，
  以及降采样的 `cloud_xyz`/`cloud_int` base64 float32，高反点优先保留，供 3D 视图渲染）。
- 可用 `?stage=0|1|2|3` 直达某一步；GUI 首页 `?tab=view3d` 直达 3D。
- 服务端口 5089，交互式 3D 集成在本 GUI 内，无需另起服务。

### 2. 命令行一键

```bash
python run_all.py --extract --no-gui   # 抽取 + 标定 + 校验，不开窗口
python run_all.py --no-gui             # 用已抽取数据重标定
```

命令行与 GUI 共用 `calibration_pipeline.py` 的同一套流程：场景列表优先取 `settings.json`
中人工确认过的 ROI 库（不再用会过期的硬编码 bag 名），标定和叠加图生成走同一实现，
因此两种方式结果一致。`--extract` 时会先扫描原始 rosbag 目录。

### 3. 浏览器交互式 3D 可视化（GUI 内置，可自由拖动视角）

运行 `python calib_gui.py`（5089），切到「交互式 3D 可视化」即可。基于 Three.js/WebGL，
**鼠标拖动旋转、滚轮缩放、右键平移**，不是静态图片。两种视图一键切换：

| 视图 | 内容 |
|---|---|
| **几何校验** | 强度着色点云 + 相机视锥（蓝）+ 圆心球（绿=雷达/红=相机）+ 拟合孔环（青）+ **拟合标定板轮廓（黄）** + 误差连线（橙，×20）+ 双坐标系 |
| **RGB 彩色点云** | 两种**着色方案**可在「场景」区下拉切换：① **累计+单图（默认，特征清晰）**：整包累计点云配一张抽查图做一次全局 z-buffer，板被多帧扫过的点密集叠加，二维码/圆孔对比度最高；② **逐帧同步（时间严格）**：每个点取自它配对帧的图像，**所有帧的点汇集后做一次全局 z-buffer**（不是逐帧各自做，单帧点云稀疏会抹平二维码纹理），对比度优于累计方案，同时保持时间对应。配对用 bag 接收时间戳（图像与点云 `header.stamp` 时钟不同源，相差约 3.45 小时，不可用）。API `/api/scene` 的 `mode=accum\|sync` 选择，meta `color_mode` / `frame_stats.zbuf_scope` 标明。无逐帧数据的 bag 自动走 `accum`。图像外点前端可压暗/中性灰/隐藏，辅助元素默认关闭、可勾选。 |

**拟合标定板轮廓**（几何校验视图，可在「辅助元素」单独勾选）：复用与孔环相同的 4 个雷达圆孔
中心拟合板面。面内两轴**按实际边长**区分——从圆心 0 的两条邻边中较长边（≈圆孔宽 `dw=0.5m`）
作板宽轴、较短边（≈`dh=0.39m`）作板高轴，**不依赖圆心编号顺序**（雷达侧 `sort_ccw` 与相机侧
`board_geometry` 顺序不同，固定索引会把矩形转 90°）。尺寸取白板物理外边界半尺寸
`BOARD_HALF_W/H = 0.70/0.52m`（按实物人工测量填入，比 marker 印刷区 0.63/0.43 大一圈），
即 1.40×1.04m。可在 `config.py` 调整，更方便的是在阶段②「标定板几何」卡片直接填
**标定板长 / 标定板宽**（POST `/api/config`，改完立即写回 `CFG.BOARD_HALF_W/H` 并刷新 3D 黄色轮廓，
无需重新标定）。后端输出 `board_outline` 线段（8×3，4 条边），前端黄色显示，
可直观检验圆心检测是否把板定位正确。

**该长宽只用于画 3D 轮廓线，不参与外参求解。**实际参与标定的板几何是「标定板几何」卡片里的
ArUco 边长 0.16m、QR/圆孔中心距（0.55/0.35、0.5/0.39）、圆孔半径 0.12m 和 ArUco ID 顺序：
相机侧 `board_geometry()` 用这些尺寸构造 solvePnP 的物点，雷达侧 `find_rectangle()` 用孔心距
0.5×0.39 从检测圆中选出 4 个孔心。全部为人工输入的实测值，算法不反推尺寸。

`ArUco IDs` 是**有序映射**，不是可以任意排序的编号列表：第 k 个 ID 对应
`camera_detect.board_geometry()` 的第 k 个几何槽位，按顺时针依次为板坐标系下的
左上、右上、右下、左下（代码里 `x_q = -1 if i%3==0 else 1`、`y_q = 1 if i<2 else -1`）。
圆孔中心也按同一槽位顺序生成，所以顺序一旦写错，圆孔与 marker 的对应关系就会错乱，外参失效。
当前标定板的槽位排布为 `[1,2;4,3]`，因此配置为 `1,2,4,3`。图像中看到的排布可能因相机安装方向
而旋转（本项目数据中图像左上/右上/左下/右下依次是 `4/3/2/1`），这是正常的，solvePnP 会自动求出
板到相机的旋转。换新板时不必手工试错：阶段②「标定板几何」卡片提供「自动识别 ID 顺序（从抽取图像）」按钮，
调用 `camera_detect.auto_detect_id_order()` 枚举检测到的 4 个 ID 的全部 24 种排列，按 solvePnP
角点重投影 RMS 打分（多张抽取图像取均值），自动取 RMS 最小的排列回填，并显示 RMS、次优值与
区分倍数。实测本项目 25 张图像：最优 RMS 0.39px、次优 15.7px（相差约 40 倍），结果 `1,2,4,3`。
原理是正确映射下角点能精确重投影，错误映射会让角点错位、RMS 暴增。前提是内参 K/D 与板子尺寸
（ArUco 边长、QR 中心距）必须填对；若最优 RMS 大于 1px 或区分度不足，页面会提示核对参数。

**帧同步是怎么做的**（`bag_extract.py` + `build_scene_sync`）：
- 提取时一次遍历 rosbag，收集全部图像帧（带 bag 接收时间）、全部点云帧（带接收时间）；
- 以**点云帧为基准**，用 `searchsorted` 找接收时间上最近的图像帧，固定上限
  `PAIR_TOL_NS=0.15s`；再按 |Δt| 分布的 MAD 做异常帧剔除
  （动态上限 = 中位数 + `PAIR_ROBUST_K×MAD`，不会超过固定上限；设 `None` 可关闭）。
  实测本数据动态上限被固定上限截断，不额外丢帧；逐帧点云与配对图像索引一起存进
  `<bag>_frames.npz`，同时写入 `clock_offset_ns`（保留帧 Δt 中位数，即系统时钟偏移）
  与 `median_abs_ns`/`mad_ns`/`dynamic_tol_ns` 供诊断。配对逻辑在 `pair_frames()` 纯函数中，
  可用合成时间戳单测；
- 5 张抽查图与 `<bag>_cloud.npy` 累计点云同时保留，供其它步骤使用；
- 可视化时逐帧投影、从各自配对图像取色，**再对所有帧的点做一次全局深度排序**：同像素点按相机系
  深度连成链，前端按强度阈值取最近合格点，最后合并抽样渲染；统计在信息栏显示"帧同步 N帧/M图 · 窗口 Xs · 配对Δt中位 Xms"，
  API meta 的 `frame_stats` 含帧数/图像数/时间差、`zbuf_scope='global'`。

**为什么 z-buffer 全局只做一次**：单帧点云稀疏——二维码每个像素区中位仅约 6 个点，若逐帧各自
z-buffer，机扫抖动会使最近点常落在方块边缘或透孔背景，黑方块被涂白、二维码被抹平。
全局一次让静止板面的点在所有帧中稳定胜出，同时每个点仍取自其配对帧图像、保持时间对应。

**候选点链 + 优先抽样**：后端不再把同像素的远点提前判为"无颜色"，而是给每个候选点保存自身像素
颜色与深度链（`zhead` / `znext`），前端按阈值回溯（17_33_33 场景 577 万点 → 约 28 万个像素链首）。
渲染默认抽 80 万点，`sync` 优先满额保留有效 RGB 候选点，避免名额被场外点浪费；不足时用其它点
补齐以保留几何全貌。阈值 30 时 `accum` 实际彩色点约 4.5 万，与可视化报告图左下角一致。

**叠加时间窗口 delay（前端可拖动）**：3D 页面「叠加时间窗口」滑杆（仅 `sync` 模式生效）
控制只用最后 N 秒的配对帧，拉到最大 = 全部帧。后端 `build_scene_sync(..., delay=秒)` 按
`pc_t` 末端对齐筛选帧；API `/api/scene` 用 `&delay=5`，`/api/scenes` 返回每个场景的
`sync_duration_s` 供前端设置滑杆范围；`frame_stats` 另含 `n_frames_all` / `duration_s` /
`used_s` / `delay_s`。实测 17_33_33（32.9s、330 帧）：全部 = 330 帧 / 28.4 万上色点；
`delay=5s` = 50 帧 / 11.2 万上色点；`delay=20s` = 201 帧 / 25.2 万上色点。

若 `data/calib_extract/` 下没有 `<bag>_frames.npz`，`build_scene` 使用整包累计点云配单张抽查图，
此时 `USE_ZBUFFER` / `USE_BEHIND_CLEANUP` / `UV_OFFSET` 等参数同样生效。

映射范围在 `gui/state.py` 配置区（两种着色方案的 z-buffer 都是全局一次；`UV_OFFSET` 逐帧/逐点生效）：
- `USE_ZBUFFER = True`：逐像素深度链。所有点投影到 uv 并保存相机系深度 z；同一像素的点按 z
  近→远连成链，每个候选点都带自身像素颜色。前端从链首开始按强度阈值挑第一个合格点，
  低强度毛边被滤掉时由次近有效点补位，不留空洞。设 `False` 则关闭深度测试、逐点直接取色
  （会出现串色）。
- `ZBUF_DROP_MODE = 'gray'`：被遮挡远点的呈现方式。`'gray'`=中性灰（默认，保持全部点云可见）；
  `'hide'`=前端真正不渲染该点（坐标移出视锥，不是染背景色）。
- `USE_BEHIND_CLEANUP = True`：**通用物体后染色点剔除**。背景点位于任意前景物体后方、投影落在
  该物体像素上时会被染色；z-buffer 管不到这种"该像素只有它一个点"的情况。判据同时满足才剔除：
  ① 投影邻域内存在深度差 `>BEHIND_MIN_GAP=2.0m` 的更近点，且该近点深度落在 `[0.4×z, z-6m]`
  的合理区间（排除其它帧的"幽灵近点"）；② 这些近点能拟合出相干局部表面片（平面中位残差
  `<BEHIND_PLANE_RESID=0.03m`），且候选点与表面片样本 3D 距离 `>BEHIND_SAME_SURFACE_R=0.25m`
  （同表面保护）；③ 相机到该点的射线与表面片相交且交点落在表面片覆盖范围内（外扩
  `BEHIND_EXTENT_M=0.08m`）；④ 该点像素颜色与前景表面颜色接近（RGB 距离 `<BEHIND_COLOR_TOL=0.12`），
  确认它确实被该物体染色。搜索半径 `BEHIND_RADIUS_PX=6`，至少 `BEHIND_MIN_SAMPLES=4` 个近点。
  不依赖标定板平面、不依赖白色/亮度、不做 ROI 裁剪；设 `False` 关闭。
  **默认阈值偏保守**：离线 `<bag>_cloud.npy` 是整包累计点云而图像只有一帧，其它时刻的近处回波
  会投影进当前图像，放松阈值会大量误伤板面点；若要更激进可下调 `BEHIND_MIN_GAP` /
  `BEHIND_COLOR_TOL` 并增大半径，但务必核对误伤。统计在信息栏显示"物体后染色剔除 N"，
  API meta 另含 `n_behind_candidates` / `n_behind_depth_pixels` / `behind_params`。
  sync 模式同样执行：在全局 z-buffer **之后**，用**所有帧点云**建全局逐像素最小深度图
  （单帧点云常常没扫到遮挡物，必须跨帧累积），再按各点配对帧的图像做颜色一致性判定，
  误染色点恢复中性灰。实测 17_28_52 场景 `delay=5s`：50 帧 / 剔除 5801 点（约 2.6s）；
  全量 263 帧剔除 14155 点（约 8s）。
- `USE_INTENSITY_FILTER = True` + `INTENSITY_MIN_DEFAULT = 30`：**低强度点上色过滤**，默认开启。
  雷达波束扫到板边缘时只有部分能量命中白板，这类"毛边点"强度只有板面点的 1/10
  （实测全量板内中位 93、板外 0~1cm 中位 7），但坐标贴着板边、会和板点云连成一片却取到背景 RGB。
  3D 页面「显示设置」提供**开关 + 强度阈值滑杆**（0~120），勾选后前端沿像素深度链回溯：
  链首强度不足就换次近点取色，**被跳过的低强度点真正不渲染**，避免它们遮挡补位的彩色点。
  **即时生效不重载场景**（强度数组与 `zhead`/`znext` 随 `/api/scene` 下发，前端 `rebuildRgb()`
  本地重算）。选「隐藏」时所有非获胜点也不渲染；其它模式只把低强度点真隐藏。
  默认阈值 30 时板内仅约 7% 暗点（二维码/圆孔真实特征）受影响，板外毛边约 80% 被滤除；
  阈值调到 10 可更保守。信息栏显示「低强度滤除 N 点」。
- `USE_ROI_CROP = False`：用全部点云（每场景 460万~580万点），不按标定 ROI 裁剪。设 `True` 则只看 ROI 内。
- `USE_BOARD_FILTER = False`：不做板面过滤，全部点参与映射。设 `True` 则只保留板面点（配合
  `BOARD_PLANE_TH=0.06`、`BOARD_MARGIN`，用 4 圆心拟合平面剔除板外背景）。
- `DEFAULT_MAX_POINTS = 800000`：原始点云太大，WebGL 无法全量渲染，故抽样渲染。默认 80 万
  与可视化报告图一致，投影进图像的候选点才足够密。URL 可覆盖：`?max_points=400000`
  （调小更快但彩色点明显变稀）。`accum` 按时间均匀抽样保留完整场景分布；
  `sync` 优先保留有效 RGB 点（见上），避免名额被场外点浪费。
- `RGB_OUTSIDE_COLOR = (0.30,0.30,0.30)`：投影到图像外 / 被深度测试丢弃的点用的中性灰（可见，不是隐藏）。

**前端手动调 UV 偏移**：3D 页面左侧「UV 偏移（像素微调）」区有两个输入框 `du`（水平）/ `dv`（垂直），
点「应用偏移」（或回车）即重新取色并**保留当前视角**原地对比，「归零」恢复。语义与真机节点
`UV_OFFSET` 一致（投影后整体平移 uv 再取色），用于手动验证/补偿系统性偏移。
信息栏与标题栏会显示当前偏移。URL 可直接指定：`?view=rgb&bag=...&du=10&dv=-5`。
后端 API 也支持 `&du=&dv=` 参数。

左侧面板：选场景、切视图、勾选辅助元素、调点大小、重置视角。3D 页面 URL 可直接指定：
`http://127.0.0.1:5089/view3d?view=rgb&bag=rosbag2_2026_11_17-17_28_52`。
Three.js 库已放在 `web_3d/vendor/`，**离线可用**。标定结果更新后 3D 视图按文件时间自动刷新。

### 4. 静态可视化图片输出（GUI 阶段③子 tab）

切到「可视化检验 → 可视化图片输出」，选场景并点「生成当前场景」或「生成全部场景」，
后端 `gui/viz_report.py` 为每个 bag 生成一张 2×2 复合图，保存在 `output/viz_report/viz_<bag>.png`
（同目录 `.json` 记录 RMS、彩色点数、滤除点数）：

| 象限 | 内容 |
|---|---|
| 左上 | 雷达点投到标定板局部 (u,v) 平面：绿色板框/孔环、每孔像素+毫米误差、平面拟合误差 |
| 右上 | 板面附近点云按相机外参斜视投影（强度着色），绿框/绿圈 + 洋红投影圆心 |
| 左下 | **RGB 彩色点云映射**：全部点云投影取色，逐像素 z-buffer 保证最近点取色；**低强度点过滤默认开启、阈值 30**，去掉板边毛边点取到背景 RGB 的问题，可在页面调整阈值或关闭 |
| 右下 | 原图上的圆心重投影叠加（绿圈=相机圆心、红叉=投影圆心、黄线=误差） |

API：`POST /api/viz_report`（`bag` 或 `all`，`use_intensity`、`intensity_min`）、
`GET /api/viz_report_status`、`GET /api/viz_report_list`、`GET /api/viz_image/<file>`。

阶段②「重投影叠加图」tab 的 `output/overlay_*.png` 由 `validate.py:draw_overlay()` 生成：
只取该场景 ROI 内的高反点投影到原图（无 ROI 时退回圆心包围盒/全场高反点），
着色沿用原方式——按相机深度 z 映射（近蓝远红、G=128）、不透明覆盖；
绿圈=相机检测圆心、洋红叉=雷达圆心经联合外参投影、黄线=误差。
不再用旧版 `x>1 & r<8` 硬编码选点（会把板面整块排除、只剩墙点糊满画面）。
生成 5 个场景约 3~4 秒，完成后图片列表自动刷新。

### 5. 分步执行（命令行/Open3D）

```bash
python bag_extract.py        # ① 从 5 个 db3 抽图像帧 + 累计点云 -> data/calib_extract/
python auto_config.py        # ② 全自动多场景标定 -> config/calibration_auto.json
python validate.py           # ③ 重投影误差 + 2D 叠加图 output/overlay_*.png
python validate_open3d.py    # ④ Open3D 交互校验（桌面窗口，按 1/2/3 切强度/RGB/高度）
```

## 当前结果（5 场景联合标定）

- 圆心对 **20**，联合 RMSE **5.69 mm**，重投影像素 RMS **1.01 px**、3D RMS **5.69 mm**。
- `T_cam_lidar`（`config/calibration.json`）：

```
[[-0.0169 -0.9999 -0.0001 -0.0717]
 [ 0.4029 -0.0067 -0.9152 -0.1152]
 [ 0.9151 -0.0155  0.4029 -0.0445]
 [ 0.      0.      0.      1.    ]]
```

## 文件结构

```
offline_calib_ros2/
├── config.py                # 统一配置：路径常量、持久化配置加载/保存、靶标与板几何
├── detectors/               # 统一检测契约：base.py（协议/注册）+ circle_aruco.py + chessboard.py + ring_detect.py（方法C）/ high_reflect_ring.py
├── scene_model.py           # 统一场景模型 Scene（与 calibration.json scenes 双向兼容）
├── config/                  # 配置与标定结果
│   ├── targets/             # 靶标定义：circle_aruco.json / chessboard.json
│   ├── intrinsics.json      # 相机内参：棋盘格标定结果（唯一来源）
│   ├── calibration.json     # 正式外参结果，GUI/校验/真机节点都从这里读
│   ├── calibration_auto.json# 命令行全自动标定的原始输出（不覆盖 calibration.json）
│   ├── calibration_chessboard.json # 方法 B 棋盘格平面标定的外参结果（不覆盖前两者）
│   ├── calibration_before_chessboard.json # 采用方法 B 结果前 calibration.json 的自动备份
│   ├── settings.json        # 持久化：bag 根目录/抽取话题 + 方法A(top层 intrinsics/geometry/roi_db) + 方法B(method_b 区块)
│   ├── quality_report.json  # 标定质量诊断：视角覆盖 / 残差偏差 / 外参不确定度
│   └── example_config       # 空占位文件（保留，不参与运行）
├── data/                    # 数据
│   ├── rosbag2/             # 5 个 rosbag2 目录（db3 + metadata.yaml），路径可在 GUI 配置
│   ├── calib_extract/       # 抽取出的图像帧 + 累计点云 + 逐帧配对数据
│   └── calib_imgs/ calib_marked/  # 内参标定时采集/标注的棋盘格图
├── output/                  # 派生输出
│   ├── overlay_*.png        # 重投影叠加验证图
│   ├── viz_report/          # 阶段③生成的 2×2 静态可视化复合图 + 统计 json
│   └── intrinsic_preview/   # 棋盘格角点标注预览
├── bag_extract.py           # rosbag2 抽取图像帧 + 累计点云 + 逐帧配对数据
├── chessboard_calib.py      # 棋盘格相机内参标定（文件夹 / 多 bag）+ detect_board_pose() 对外参图求板位姿
├── chessboard_extrinsic.py  # 方法 B：棋盘格平面约束外参求解（Kabsch 初值 + 点到平面最小二乘）
├── camera_detect.py         # ArUco solvePnP（含畸变）-> 圆孔相机系/像素圆心
├── lidar_detect.py          # 平面拟合 + 边界点 + RANSAC 圆 -> 4 孔心（雷达系）
├── calibrate.py             # 圆心对应 + SVD 刚体求解
├── auto_config.py           # 全自动：内参/ArUco/自动ROI + 多场景联合标定
├── validate.py              # 重投影误差 + 2D 叠加（含畸变投影 distort/project）
├── validate_open3d.py       # Open3D 桌面校验（视锥/圆心/误差线/RGB 映射）
├── calib_gui.py             # GUI 入口（Flask，5089）：注册蓝图 + 启动
├── gui/                     # GUI 内部实现
│   ├── index.html           # 浏览器主页面（内嵌 CSS/JS）
│   ├── acquire.py           # 阶段⓪数据采集 API（话题发现 / 录制 / 棋盘格采集 / 停止 / 日志）
│   ├── basic.py             # 基础配置 / bag 列表 API
│   ├── intrinsic.py         # 棋盘格内参标定 API
│   ├── extrinsic.py         # 抽取 / ROI 确认 / 方法 A 外参标定 / 结果 API
│   ├── chessboard_ext.py    # 方法 B 棋盘格外参 API：点云点选板面 / 图像角点 / 采集 / 求解 / 采用
│   ├── ring_ext.py          # 方法 C 高反圆环检测预览 API（实验性）
│   ├── scene_builder.py     # 点云取色、z-buffer、后染色剔除、辅助几何
│   ├── scene.py             # 3D 页面与 /api/scene
│   ├── viz_report.py        # 阶段③静态可视化图片生成与 API
│   └── state.py             # 共享常量、任务状态、配置同步
├── web_3d/                  # 3D 前端：index.html（可视化）/ quality.html（质量诊断位姿）/ roi.html（圆孔ROI框选）/ chessboard_pick.html（方法 B 点选板面）+ vendor/
├── run_all.py               # 命令行一键流水线（调用 calibration_pipeline）
├── calibration_pipeline.py  # GUI / CLI 共用的标定流程：场景解析、配置应用、标定、叠加图
├── calibration_quality.py   # 质量诊断：视角覆盖、系统偏差、bootstrap 不确定度
├── scripts/                 # 阶段⓪调用的采集脚本 + 独立辅助脚本
│   ├── view3d_server.py     # 独立 3D 服务（GUI 已内置 3D，通常无需启动）
│   ├── ros2_colorize_cloud.py  # 真机单文件节点：图像+点云 -> RGB 彩色点云
│   ├── record_bag.py        # ROS2 bag 录制（封装 ros2 bag record，sqlite3）
│   ├── collect_calib_img.py # 棋盘格采集：实时话题 / bag / 图片文件夹
│   ├── calib.py             # （附）棋盘格相机内参标定，输出 config/intrinsics.json
│   └── test_view.py         # OpenCV 显示测试窗口
```

## 自动 ROI 原理

板是"雷达前方最密的高反块"：高反点(int>60) + 距离筛选 → 3D 体素密度峰值定位板中心
→ 峰值邻域严格平面拟合求法向。法向不假设朝 +x：取**最大分量翻正**（本数据集实测约
`[0.08, 0.93, -0.36]`，板面朝 +y），朝 x 时才用经验偏移，否则直接用拟合出的板面中心。
关键：给 `lidar_detect.detect()` 传 `plane_hint=(中心,法向)`，跳过它对 ROI 边缘敏感的
内部平面拟合。人工确认的 ROI 直接覆盖自动框，法向在框内高反点上重新拟合。
另外 4 个圆孔无 ID、矩形有 180° 对称歧义：单场景 RMSE 可能相近但外参完全相反，
`auto_calibrate()` 枚举所有低残差对应并按**多场景外参一致性**全局挑选，避免联合 RMSE 虚高。
当前 5 个场景（人工确认 ROI）联合 RMSE 约 4.65 mm。

### 质量诊断

仅看 RMSE 无法判断结果是否可信。`calibration_quality.py` 在每次标定后生成
`config/quality_report.json`（GUI 结果页也显示摘要），报告三类指标：

- **视角覆盖**：各场景板面法向的两两夹角与分布各向同性。最小夹角小于 15° 时
  旋转/平移耦合、外参退化；当前数据的 5 个视角法向夹角仅 3.8°~26.4°，被判为退化，
  应补充板面朝向明显不同的场景再标定。
- **残差系统偏差**：残差均值与随机噪声的比值，显著非零说明圆心提取/时间同步/
  畸变模型存在系统误差。
- **外参不确定度**：bootstrap 重采样估计的平移/旋转标准差；平移超过 10mm 或
  旋转超过 1° 给出警告。

综合判定为 `good` / `warning` / `poor`。CLI 会打印摘要；GUI 在「外参结果」卡片显示一行摘要，
完整报告放到「③ 可视化检验 → 质量诊断」tab。

该 tab 内嵌三维场景，通过 `/api/quality_poses` 展示每个 bag 的标定板位姿：

- **雷达系 / 相机系切换**：相机系板面法向与质量报告一致，雷达系法向由 `R_cam_lidarᵀ` 旋转得到，两视图夹角相同；
  两个视图都画出**雷达 XYZ 与相机 XYZ 两套坐标轴**（X 红 / Y 绿 / Z 蓝，蓝标签 LIDAR、黄标签 CAMERA），
  另一套轴按外参旋转；雷达系视图额外画相机视锥，相机系视图不画雷达视锥（雷达 FOV 不由相机内参定义）；
  可用顶栏「坐标轴」单独开关；
- **颜色**表示一块板与其他视角的最小法向夹角（红 &lt;15° 退化、橙 15~25° 偏集中、绿 ≥25° 充足）；
- **法向分布球**把所有法向归一到同一原点，聚成一束即视角退化；打开「误差连线 ×20」可放大查看另一传感器反算点与检测点的偏差；
- 无 WebGL 时自动回退 Canvas 2D 正交投影（俯视 XY / 侧视 XZ），指标、场景列表与夹角表仍可用。

## 真机彩色点云节点

```bash
source /opt/ros/humble/setup.bash
python3 scripts/ros2_colorize_cloud.py
```

- 订阅 `/business_vis_image_raw` + `/points2`，`ApproximateTimeSynchronizer` 配对（slop 0.05s）。
- 外参与内参从 `config/calibration.json` 和 `config/intrinsics.json`（或 settings.json 里 GUI 保存的 K/D）
  启动时加载，文件缺失才回退到脚本内置值；真机若有 camera_info，把 `CAM_INFO_TOPIC` 填上即可覆盖。
- 外参文件缺失时才回退到文件顶部的内置值；正常从 `config/calibration.json` 读取，重新标定后节点重启即生效。
- 发布 `/colored_cloud`（packed-float rgb 字段），RViz Color Transformer 选 **RGB8**。
- 默认 `USE_ZBUFFER=True`（遮挡剔除，避免背景贴到板前）。
- 首帧/每 100 帧打印【诊断】：encoding/分辨率/内参来源/时间戳差/投影覆盖率。
  `SAVE_DEBUG_FRAMES=True` 可存原图 PNG + 彩色 PLY 供离线核对。
- `UV_OFFSET=(du,dv)` 为像素微调开关，仅用于验证"整圈串色=系统性偏移"假设。

## 依赖

`numpy scipy opencv-python pyyaml open3d flask rosbags`，版本锁定见 `requirement.txt`
（读/写 db3 用 `rosbags`，纯 Python，**无需 ROS 环境**；
只有实时采集/真机节点才需要 rclpy/sensor_msgs/cv_bridge/message_filters 和已 source 的 ROS2 环境）。

## 数据采集（GUI 阶段⓪ / 独立 CLI 脚本）

两个脚本都在 `scripts/`，既可单独运行，也由 GUI 阶段⓪封装调用：GUI 负责收集话题、
起停后台子进程并轮询日志；真正的 ROS2 订阅、QoS 匹配、写 bag 与 cv2 预览窗口都在脚本内完成
（GUI 自身不需要 `rclpy`）。离线标定阶段仍可完全不依赖 ROS2。

阶段⓪提供：`POST /api/acquire/topics` 发现话题、`/api/acquire/record` 启动录制、
`/api/acquire/chessboard` 启动棋盘格采集、`/api/acquire/stop` 停止、
`GET /api/acquire/status` 轮询日志。运行方式可选本机（可先 source setup.bash）或 SSH 远端 ROS2 主机，
远端脚本目录默认 `~/offline_calib_ros2/scripts`。

### 1. 录制相机-雷达 bag：`scripts/record_bag.py`

封装 ROS2 官方 `ros2 bag record`，而不是在 Python 里自己订阅话题。图像话题和点云话题必填，
可追加任意话题，可勾选录制 camera_info 与 tf/tf_static；输出强制用 `sqlite3`，
生成的 `.db3` + `metadata.yaml` 可直接放进 `data/rosbag2/` 供后续抽取/标定使用。

```bash
# 先看当前 ROS2 有哪些话题
python scripts/record_bag.py --list-topics

# 必填两项 + 可选 camera_info / tf + 自定义附加话题
python3 scripts/record_bag.py \
    --image-topic /business_vis_image_raw \
    --cloud-topic /points2 \
    --with-camera-info --with-tf \
    --extra-topic /vlm_obstacle_detections \
    --output calib_20261125

# 只看会执行什么命令（无 ROS2 环境也能检查）
python scripts/record_bag.py --image-topic /img --cloud-topic /pts --dry-run
```

常用参数：`--duration N` 录制 N 秒后自动停止、`--ros-setup /opt/ros/humble/setup.bash`
在非交互 shell 里先 source、`--ssh user@robot` 从本机遥控远端 Linux 采集机。
在 Windows Git Bash 里传 `/topic` 需加 `MSYS_NO_PATHCONV=1`，否则参数会被改写成盘符路径。

### 2. 棋盘格图像采集：`scripts/collect_calib_img.py`

支持三种来源，统一做角点检测、角度筛选并保存：

```bash
# 实时话题：rclpy + cv_bridge 订阅，cv2 窗口实时预览，ESC/q 退出
python3 scripts/collect_calib_img.py --source topic --image-topic /business_vis_image_raw --max-images 30

# 从已有 bag 取图（纯 Python，不需要 ROS2）
python scripts/collect_calib_img.py --source bag --bag rosbag2_2026_11_17-17_28_52

# 从图片文件夹取图（纯 Python）
python scripts/collect_calib_img.py --source folder --folder data/calib_imgs
```

结果写入 `data/calib_imgs/calib_NNN.png`、`data/calib_marked/mark_NNN.png`，
并生成 `data/calib_imgs/collection_info.json`。默认接着已有编号存，不会覆盖旧图；
`--no-window` 可关闭预览窗口，`--overwrite` 从 000 开始覆盖。

## 内参标定（可选）

推荐用 GUI 第①步，或 `python chessboard_calib.py --folder data/calib_imgs`。
旧的 `scripts/calib.py` 也可用：在真机跑 `python3 scripts/collect_calib_img.py` 采集到
`data/calib_imgs/`，再 `python scripts/calib.py` 得到 `config/intrinsics.json`。
板参数为 7×4 内角点、方格 0.08m，可在 GUI 第①步或各脚本参数中修改。
