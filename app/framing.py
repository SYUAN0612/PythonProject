"""拍照前的实时取景与区域选择。只有确认开始后才交给记录流程。"""

import tkinter as tk
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageTk

Point = tuple[float, float]
Rect = tuple[float, float, float, float]


def image_point(x: int, y: int, canvas_size: tuple[int, int], image_size: tuple[int, int],
                *, clamp: bool = False) -> Point | None:
    """居中显示时将鼠标坐标映射到源图。起点不能落在两侧留白中。"""
    w, h = image_size
    if w <= 0 or h <= 0:
        return None
    u = (x - (canvas_size[0] - w) // 2) / w
    v = (y - (canvas_size[1] - h) // 2) / h
    if not clamp and not (0 <= u <= 1 and 0 <= v <= 1):
        return None
    return min(1., max(0., u)), min(1., max(0., v))


def bounds(rect: Rect, w: int, h: int) -> tuple[int, int, int, int]:
    u, v, s, t = rect
    return round(min(u, s)*w), round(min(v, t)*h), round(max(u, s)*w), round(max(v, t)*h)


def capture_area(frame: np.ndarray, rect: Rect | None) -> np.ndarray:
    if rect is None:
        return frame
    x, y, end_x, end_y = bounds(rect, frame.shape[1], frame.shape[0])
    return np.ascontiguousarray(frame[y:end_y, x:end_x])


def mark_area(frame: np.ndarray, rect: Rect | None, *, grid=False) -> np.ndarray:
    """仅在预览副本上绘制选框及三分线。"""
    if rect is None:
        return frame
    x, y, r, b = bounds(rect, frame.shape[1], frame.shape[0])
    display = cv2.convertScaleAbs(frame, alpha=0.38)
    display[y:b, x:r] = frame[y:b, x:r]
    if r > x and b > y:
        if grid:
            for i in (1, 2):
                u, v = x+(r-x)*i//3, y+(b-y)*i//3
                cv2.line(display, (u, y), (u, b-1), (210, 225, 211), 1)
                cv2.line(display, (x, v), (r-1, v), (210, 225, 211), 1)
        cv2.rectangle(display, (x, y), (r-1, b-1), (148, 242, 93), 2)
    return display


class FramingView(tk.Frame):
    """独立管理预览计时器。取消时释放相机，确认时移交同一台相机。"""

    def __init__(self, root, cap, on_finish: Callable, interval=33):
        super().__init__(root, bg="#F5F5EF")
        self.cap = cap
        self.on_finish = on_finish
        self.interval = interval
        self.timer = self.photo = None
        self.rect = self.origin = self.drag = None
        self.size = None
        self.failures = 0
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        host = tk.Frame(self, bg="#142D29")
        host.grid(row=0, column=0, sticky="nsew")
        self.screen = tk.Label(host, bg="#142D29", bd=0, highlightthickness=0,
                               fg="white", text="正在连接摄像头…", cursor="crosshair")
        self.screen.place(relwidth=1, relheight=1)
        self.screen.bind("<ButtonPress-1>", self._begin)
        self.screen.bind("<B1-Motion>", self._move)
        self.screen.bind("<ButtonRelease-1>", self._end)

        panel = tk.Frame(self, width=290, padx=17, pady=17, bg="white")
        panel.grid(row=0, column=1, sticky="ns", padx=(14, 0))
        panel.pack_propagate(False)

        def label(text, size=10, color="#465F55", bold=False, gap=6):
            widget = tk.Label(panel, text=text, font=("Microsoft YaHei UI", size, "bold" if bold else "normal"),
                              fg=color, bg="white", wraplength=250, justify="left", anchor="w")
            widget.pack(fill="x", pady=(0, gap))
            return widget

        def button(text, command, primary=False):
            widget = tk.Button(panel, text=text, command=command, relief="flat", bd=0,
                               bg="#176854" if primary else "#E8EFEB",
                               fg="white" if primary else "#244B40", cursor="hand2",
                               font=("Microsoft YaHei UI", 10, "bold"), pady=7)
            widget.pack(fill="x", side="bottom", pady=(7, 0))
            return widget

        button("取消预览", self.cancel)
        self.restore = button("恢复全画面", self._reset)
        self.restore.configure(state="disabled")
        self.confirm = button("开始记录", self.accept, True)
        self.confirm.configure(state="disabled")
        label("调整机位", 15, "#163A31", True)
        label("当前只预览，不会保存照片。", 10, "#176854", True, 20)
        label("01   固定镜头，对准作品", 10, "#163A31", True)
        label("让桌面占据大部分画面，避开彩灯和移动的背景。", gap=17)
        label("02   拖动鼠标框选拍摄区", 10, "#163A31", True)
        label("只比较和保存框内画面。识别手部仍用完整画面，请把手完全移出镜头。", gap=15)
        self.info = label("正在读取画面…", 10, "#176854", True)
        self.grid(row=1, column=0, columnspan=2, rowspan=3, sticky="nsew", padx=22, pady=(0, 16))
        self.lift()
        self.timer = self.after_idle(self._poll)

    def _point(self, event, clamp=False):
        if self.photo is None:
            return None
        return image_point(event.x, event.y, (self.screen.winfo_width(), self.screen.winfo_height()),
                           (self.photo.width(), self.photo.height()), clamp=clamp)

    def _begin(self, event):
        self.origin = self._point(event)
        if self.origin is not None:
            self.confirm.configure(state="disabled")

    def _move(self, event):
        if self.origin is not None:
            self.drag = (*self.origin, *self._point(event, True))

    def _end(self, event):
        if self.origin is None:
            return
        self._move(event)
        x, y, r, b = bounds(self.drag, *self.size)
        if r-x < 96 or b-y < 72:
            self.info.configure(text="选框太小，已保留原范围。请重新拖选。", fg="#A34928")
        else:
            self.rect = self.drag
            self._describe()
        self.origin = self.drag = None
        if not self.failures:
            self.confirm.configure(state="normal")

    def _describe(self):
        w, h = self.size
        if self.rect:
            x, y, r, b = bounds(self.rect, w, h)
            text = f"选区   {r-x} × {b-y} 像素"
        else:
            text = f"全画面   {w} × {h} 像素"
        self.info.configure(text=text, fg="#176854")
        self.restore.configure(state="normal" if self.rect else "disabled")
        self.confirm.configure(text="按选区开始记录" if self.rect else "全画面开始记录")

    def _reset(self):
        self.rect = self.drag = self.origin = None
        if self.size:
            self._describe()
            if not self.failures:
                self.confirm.configure(state="normal")

    def _poll(self):
        self.timer = None
        try:
            ok, frame = self.cap.read()
        except cv2.error:
            ok, frame = False, None
        if not ok or frame is None:
            self.failures += 1
            self.confirm.configure(state="disabled")
            self.info.configure(text="读取失败，正在重试。也可返回后切换摄像头。", fg="#A34928")
            self.timer = self.after(240, self._poll)
            return
        size = frame.shape[1], frame.shape[0]
        if self.size != size or self.failures:
            self.size = size
            self.failures = 0
            self._describe()
            if self.origin is None:
                self.confirm.configure(state="normal")
        marked = mark_area(frame, self.drag or self.rect, grid=True)
        w, h = self.screen.winfo_width(), self.screen.winfo_height()
        if min(w, h) > 1:
            scale = min(w/size[0], h/size[1])
            target = max(1, round(size[0]*scale)), max(1, round(size[1]*scale))
            resized = cv2.resize(marked, target, interpolation=cv2.INTER_LINEAR)
            self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
            self.screen.configure(image=self.photo, text="")
        self.timer = self.after(self.interval, self._poll)

    def close(self, *, keep_camera=False):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        # 取景控件存在循环引用。必须在 Tk 主线程、交给手部模型之前释放预览图，
        # 否则模型线程回收 PhotoImage 时会请求 Tk 删除图像，和等待推理的界面互锁。
        self.photo = None
        if self.cap is not None and not keep_camera:
            self.cap.release()
        self.cap = None
        self.destroy()

    def cancel(self):
        self.close()
        self.on_finish(None, None)

    def accept(self):
        if self.size is None or self.failures or self.origin is not None:
            return
        cap = self.cap
        self.close(keep_camera=True)
        self.on_finish(cap, self.rect)
