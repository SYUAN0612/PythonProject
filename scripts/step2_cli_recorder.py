"""阶段 2 验证脚本：命令行自动拍照（支持 --always-save 临时模式与正式变化判断模式）。"""

import argparse
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import AppConfig, DEFAULT_ALBUMS_DIR, DEFAULT_MODEL_PATH
from app.gui import open_camera, parse_camera_index
from app.hand_detector import HandDetector
from app.scene_change import build_scene_change_detector
from app.session_manager import RecordingSession


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段 2：命令行自动拍照流程验证")
    parser.add_argument("--camera", type=str, default="0", help="摄像头编号（默认 0，范围 0~10）")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="模型文件路径")
    parser.add_argument("--albums-dir", type=Path, default=DEFAULT_ALBUMS_DIR, help="相册保存目录")
    parser.add_argument(
        "--always-save",
        action="store_true",
        help="使用始终返回 True 的临时变化判断函数，仅验证状态机与自动编号存图",
    )
    args = parser.parse_args()

    try:
        cam_idx = parse_camera_index(args.camera)
    except ValueError as exc:
        parser.error(str(exc))

    config = AppConfig(camera_index=cam_idx, model_path=args.model, albums_dir=args.albums_dir)
    cap = open_camera(config.camera_index, config.camera_width, config.camera_height)
    if cap is None:
        print("错误：无法打开摄像头，请检查连接或是否被其他程序占用。")
        sys.exit(1)

    detector_fn = (
        (lambda _prev, _curr: True)
        if args.always_save
        else build_scene_change_detector(config)
    )
    session = RecordingSession(
        config.albums_dir,
        baseline_stable_seconds=config.baseline_stable_seconds,
        hand_leave_stable_seconds=config.hand_leave_stable_seconds,
        result_banner_seconds=config.result_banner_seconds,
        change_detector=detector_fn,
    )
    try:
        session_dir = session.start()
    except OSError as exc:
        cap.release()
        print(f"错误：无法创建相册目录（{config.albums_dir}）：{exc}")
        sys.exit(1)
    mode_label = "临时模式(始终返回 True)" if args.always_save else "正式模式"
    print(f"开始记录 [{mode_label}]，保存目录：{session_dir}")
    print("按 q 停止记录并退出。")

    last_status = ""
    try:
        with HandDetector(args.model, num_hands=2) as detector:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    step = session.handle_read_failure()
                    if step.status_text != last_status:
                        print(f"[提示] {step.status_text}")
                        last_status = step.status_text
                    if cv2.waitKey(80) & 0xFF == ord("q"):
                        break
                    continue

                detection = detector.detect(frame)
                step = session.process_frame(frame, detection.hand_count)

                if step.event == "saved" and step.saved_photo is not None:
                    print(f"[已保存] {step.saved_photo.path.name} (共 {len(session.photos)} 张)")
                elif step.event == "skipped":
                    print(f"[已跳过] {step.status_text}")
                elif step.status_text != last_status:
                    print(f"[状态] {step.status_text} - {step.detail_text}")
                last_status = step.status_text

                preview = HandDetector.draw_landmarks(frame, detection)
                cv2.putText(
                    preview,
                    f"Photos: {len(session.photos)} | Hands: {detection.hand_count}",
                    (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 220, 120),
                    2,
                )
                cv2.imshow("Step 2 - CLI Recorder (Press q to stop)", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        sys.exit(f"检测中断，请检查摄像头及模型文件。{exc}")
    finally:
        session.stop()
        cap.release()
        cv2.destroyAllWindows()
        print(f"已停止记录，共保存 {len(session.photos)} 张照片，目录：{session_dir}")


if __name__ == "__main__":
    main()
