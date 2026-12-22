"""阶段 1 验证脚本：跑通摄像头与 MediaPipe Hand Landmarker（区分 0、1、2 只手）。"""

import argparse
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import DEFAULT_MODEL_PATH
from app.gui import open_camera, parse_camera_index
from app.hand_detector import HandDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段 1：摄像头读取与 0/1/2 只手检测验证")
    parser.add_argument("--camera", type=str, default="0", help="摄像头编号（默认 0，范围 0~10）")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="模型文件路径")
    args = parser.parse_args()

    try:
        cam_idx = parse_camera_index(args.camera)
    except ValueError as exc:
        parser.error(str(exc))

    cap = open_camera(cam_idx, 960, 540)
    if cap is None:
        print("错误：无法打开摄像头，请检查连接或是否被其他程序占用。")
        sys.exit(1)

    last_reported = -1
    print("已启动摄像头手部检测（按 q 退出）...")
    try:
        with HandDetector(args.model, num_hands=2) as detector:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("警告：读取画面失败，等待下一帧...")
                    if cv2.waitKey(80) & 0xFF == ord("q"):
                        break
                    continue

                result = detector.detect(frame)
                if result.hand_count != last_reported:
                    print(f"检测到手的数量：{result.hand_count}")
                    last_reported = result.hand_count

                preview = HandDetector.draw_landmarks(frame, result)
                cv2.putText(
                    preview,
                    f"Hands: {result.hand_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (0, 220, 120),
                    2,
                )
                cv2.imshow("Step 1 - Hand Check (Press q to quit)", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        sys.exit(f"检测中断，请检查摄像头及模型文件。{exc}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
