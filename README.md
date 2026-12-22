# 拼搭进度相册（Build Progress Album）

基于 **MediaPipe Hand Landmarker + OpenCV + Tkinter** 的本地 Python 桌面应用。用户拼积木、拼图或做手工时，只需固定摄像头并点击一次「开始记录」，程序会在每次操作结束、手离开画面约 1 秒后自动判断桌面是否有明显变化，有变化则按顺序存照并更新相册缩略图，无变化则跳过。

## 取景版 · 实拍步骤

1. 在电脑旁摆好材料，打开软件，点「调整机位」。这时只预览，不会建立相册或拍照。点「取消预览」或按 Esc 可以返回。
2. 固定镜头，让作品尽量占满画面。可在预览上拖一个矩形，避开灯带、窗户和走动的背景。选区太小会提示重新拖动。「恢复全画面」可取消选区。
3. 点击「按选区开始记录」，撤出双手并等底图保存。程序在完整画面中检测手，只用选区比较变化、保存 JPG 及导出 GIF。绿色边框和手部标记只在预览中显示。框外内容不会保存，请给成品留够空间。
4. 记录过程中可查看「已保存」和「已跳过」计数。每轮无明显变化只累计一次跳过。第一张底图计入保存张数。该统计只适用于当前记录，载入旧相册时只显示照片数。
5. 推荐用标准档测试「空桌 → 放一块 → 只指不动 → 加一块」。预期依次为 1、2、2、3 张，第三步跳过一次。演示前检查回看和 GIF 的画面范围。

直接点「开始记录」始终拍摄全画面。每次需要限定范围时，在开始本轮拍摄前重新框选。原有调试脚本仍按全画面工作。

## 快速开始

Windows 电脑安装 64 位 Python 3.12（含 Tkinter），解压整个工程后双击 `start.cmd`。首次运行会在工程目录中创建独立的 `.venv` 并联网安装依赖。再次运行可直接启动。建议将压缩包解压到可写的普通文件夹。

- 想先体验，请点「浏览示例相册」。九张彩纸小屋图由程序合成，供回看和导出演示。点击缩略图或左右方向键翻页，再点「导出 GIF」选择保存位置。
- 实拍时先固定摄像头，点「开始记录」，等第一张底图出现后再伸手拼搭。手离开约一秒后屏幕会显示保存或跳过。点「停止记录」后可回看和导出。
- 打开已有相册时点「载入相册」，选中含 `001.jpg` 等编号照片的子文件夹。照片按编号数值排序，支持交接版保存的相册。
- 导出至少需要两张照片。GIF 循环播放，每步 0.55 秒，末帧 1.6 秒。程序保留原图，导出文件长边最多 800 像素，长序列会适当缩小。照片缺失时会提示错误。

### 停止、回看和再次记录

点击「停止记录」后，程序取消下一帧采集并释放相机，保留当前相册。可以直接翻页、导出 GIF 或再次开始。每次开始都会新建目录并从 001.jpg 编号。
同一个窗口复用已加载的手部模型，停止期间不会继续读取相机。关闭整个应用时，程序在后台清理模型，命令行窗口可能会延迟几秒退出。

### 选择灵敏度

| 档位 | 最小变化面积 | 适合的画面 |
| --- | ---: | --- |
| 精细 | 0.12% | 较小的拼块、固定光源 |
| 标准 | 0.35% | 一般拼搭和手工，默认档位 |
| 稳健 | 1.20% | 大块材料、小幅环境干扰 |

记录中可切换档位，下一次撤手时生效。面积指缩放、去噪后的变化像素占比。大范围局部阴影仍可能触发拍照，建议固定光源，避免身体遮光。

## 目录结构

```text
build_progress_album/
├── start.cmd                    # Windows 启动脚本
├── main.py                      # 桌面应用主入口
├── requirements.txt             # 依赖版本清单（统一使用 opencv-contrib-python，避免重复安装）
├── models/
│   └── hand_landmarker.task     # MediaPipe 官方手部关键点模型（约 7.8 MB）
├── albums/                      # 运行后自动生成，每次记录创建 session_YYYYMMDD_HHMMSS/
├── app/
│   ├── album.py                 # 读取已有相册、导出 GIF
│   ├── config.py                # 集中参数配置（计时、桌面变化阈值、摄像头与路径等）
│   ├── framing.py               # 取景预览、画面选区与相机交接
│   ├── hand_detector.py         # MediaPipe Hand Landmarker 封装（最多检测 2 只手）
│   ├── scene_change.py          # 约定接口 has_scene_changed 与配置工厂 build_scene_change_detector
│   ├── session_manager.py       # 拍摄状态机与 001.jpg、002.jpg 自动编号存图
│   └── gui.py                   # Tkinter 桌面窗口（预览、开始/停止、状态提示、缩略图回看）
├── scripts/
│   ├── step1_hand_check.py      # 阶段 1：命令行摄像头与 0/1/2 只手检测验证
│   ├── step2_cli_recorder.py    # 阶段 2：命令行自动拍照验证（支持 --always-save）
│   ├── compare_versions.py      # 13 组离线对照样本
│   └── tune_threshold.py        # 桌面变化判断阈值调优辅助脚本
├── samples/示例相册/            # 9 张合成拼搭进度图
└── tests/
    ├── test_framing.py          # 取景范围、相机交接与跳过计数
    ├── test_stop.py             # 停止、连续录制、模型复用和异常重试
    ├── test_finishing.py        # 变化检测、导出与中断恢复回归测试
    └── test_core.py             # 覆盖 5 项联合验收标准、参数接入与异常校验的自动化测试
```

---

## 一、在新电脑上从零安装与运行

### 1. 环境要求

- **操作系统**：已在 Windows 上对离线流程进行测试
- **Python 版本**：64 位 Python 3.12（需自带 `tkinter`，Windows 官方安装包默认勾选 `tcl/tk and IDLE`）
- **硬件**：任意可用 USB 摄像头或笔记本内置摄像头

可在终端确认 Python 与 Tkinter 是否可用：

```powershell
python --version
python -c "import tkinter; print('Tkinter OK')"
```

### 2. 创建虚拟环境并安装依赖

进入项目根目录 `build_progress_album`，按以下顺序执行：

```powershell
cd build_progress_album
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> 如官方源下载较慢，可改用国内镜像安装：
> ```powershell
> .\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
> ```

**依赖说明**（见 `requirements.txt`）：
- `mediapipe==1.4.0`
- `opencv-contrib-python==5.1.0.95`（`mediapipe` 本身依赖 `opencv-contrib-python`，请**不要**额外再安装 `opencv-python`，避免同一环境下出现两个 OpenCV 发行版冲突）
- `pillow==13.0.0`
- `numpy==2.5.5`

> **macOS / Linux 命令差异**：将上述命令中的 `.\.venv\Scripts\python.exe` 替换为 `./.venv/bin/python` 即可。

### 3. 获取并放置手部检测模型文件

如果交付包里已经自带 `models/hand_landmarker.task`（约 7.8 MB），可跳过本步。若缺失或需要重新下载：

- **官方下载地址**：
  `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
- **目标放置位置**：
  `build_progress_album/models/hand_landmarker.task`

PowerShell 一键下载命令：

```powershell
New-Item -ItemType Directory -Force -Path "models" | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models\hand_landmarker.task"
```

也可以直接用浏览器打开上述链接下载，然后手动放到 `build_progress_album\models\` 目录下。

### 4. 启动桌面应用

```powershell
.\.venv\Scripts\python.exe main.py
```

可选启动参数：
- `--camera 1`：指定其他编号的摄像头（默认 `0`，有效范围 `0~10`）
- `--model <路径>`：指定自定义 `hand_landmarker.task` 模型路径
- `--albums-dir <路径>`：指定相册保存根目录（默认 `build_progress_album/albums`）

---

## 二、使用流程与照片存放位置

1. 固定摄像头对准桌面，点击右侧 **「开始记录」**。
2. 画面连续约 1 秒无手时，自动保存第一张底图 `001.jpg`。
3. 每次伸手操作时状态切换为 **「等待手离开」**。最后一只手离开画面满约 1 秒后，程序将当前帧与上一张已保存照片比较：
   - 有明显变化：保存下一张（`002.jpg`、`003.jpg`...）、更新底部缩略图，并提示 **「已保存」**；
   - 无明显变化：跳过不存，沿用原对比基准，并提示 **「桌面无明显变化，已跳过」**。
4. 点击 **「停止记录」** 释放摄像头，保留全部照片。此时可点击底部缩略图或使用键盘 `←` / `→` 方向键翻看历史进度照片。
5. **照片存放位置**：每次点击「开始记录」都会在 `build_progress_album/albums/` 下新建独立文件夹（如 `albums/session_20261217_193000/`），照片按拍摄顺序编号为 `001.jpg`、`002.jpg`...；也可在界面点击 **「查看文件夹」** 直接定位文件夹。

---

## 三、测试与分阶段验证脚本

### 1. 运行自动化单元测试（无需摄像头）

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 2. 分阶段命令行验证（需连接摄像头）

- **阶段 1：验证摄像头读取与 0 / 1 / 2 只手检测**
  ```powershell
  .\.venv\Scripts\python.exe scripts\step1_hand_check.py
  ```
- **阶段 2：命令行自动拍照（先用 `--always-save` 测流程，再去掉参数测正式变化判断）**
  ```powershell
  .\.venv\Scripts\python.exe scripts\step2_cli_recorder.py --always-save
  .\.venv\Scripts\python.exe scripts\step2_cli_recorder.py
  ```
- **阈值调优工具（输出两张桌面照片的变化像素占比）**
  ```powershell
  .\.venv\Scripts\python.exe scripts\tune_threshold.py albums\session_xxx\001.jpg albums\session_xxx\002.jpg
  ```

---

## 四、变化判断与对照实验

- **参数集中配置**：[app/config.py](app/config.py) 中的 `AppConfig` 已完整接入主程序与命令行脚本，直接修改 `compare_width`、`compare_height`、`blur_kernel_size`、`pixel_diff_threshold`、`changed_area_ratio_threshold`、`max_global_luma_compensation`、`chroma_diff_threshold` 并重启即可生效。精细与稳健档单独覆盖面积阈值。
- **核心变化判断实现**：[app/scene_change.py](app/scene_change.py) 中的 `analyze_scene_change`、`build_scene_change_detector` 与约定接口 `has_scene_changed(previous_frame, current_frame) -> bool`，亮度通道经过有限幅度的中位数曝光补偿，亮度残差大于 25 或任一色度差大于 20 即标记变化。开运算去噪后按面积判定。

在工程目录执行 `.\.venv\Scripts\python.exe scripts\compare_versions.py`。脚本对同一批 960×540 的合成图像运行交接版灰度算法与新版三档算法。13 个场景的预期行为包含 8 次保存和 5 次跳过。输出用于复现特定边界条件，实机效果需另外记录。

---

## 五、常见问题排查

| 现象 | 排查方式 |
| :--- | :--- |
| 提示「无法打开摄像头，请检查连接或是否被其他程序占用」 | 关闭系统相机/微信/腾讯会议等占用摄像头的程序；若电脑有多个摄像头，在右侧将「摄像头」编号切换为 `1` 或 `2` 后重试。 |
| 提示「摄像头编号输入无效」 | 摄像头编号范围为 0 至 10，请输入整数。 |
| 提示「相册目录创建失败」 | 检查 `--albums-dir` 指向路径是否有效、磁盘是否只读或被同名文件占用。 |
| 提示「未找到手部检测模型文件」 | 确认 `models/hand_landmarker.task` 存在且大小约为 7.8 MB。 |
| 控制台出现 `INFO: Created TensorFlow Lite XNNPACK...` 或 `W0000 landmark_projection_calculator` | MediaPipe 底层引擎的常规运行日志，非报错，不影响正常检测与存照。 |
