"""基于 Tkinter 的拼搭进度相册桌面应用界面。"""

from concurrent.futures import Future, ThreadPoolExecutor
import logging
import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

from app.album import export_gif, read_album
from app.config import AppConfig, PROJECT_ROOT
from app.hand_detector import HandDetector
from app.framing import FramingView, Rect, capture_area, mark_area
from app.scene_change import build_scene_change_detector, with_sensitivity
from app.session_manager import PhotoRecord, RecordingSession, load_bgr_image


def parse_camera_index(raw_value: str, *, max_index: int = 10) -> int:
    """校验并解析摄像头编号，仅允许 0 ~ max_index 的非负整数。"""
    text = str(raw_value).strip()
    if not text or not text.isdigit():
        raise ValueError(f"摄像头编号必须是 0 到 {max_index} 之间的整数，当前输入为：{raw_value!r}")
    index = int(text)
    if index < 0 or index > max_index:
        raise ValueError(f"摄像头编号超出范围（0 ~ {max_index}），当前输入为：{index}")
    return index


def open_camera(camera_index: int, width: int, height: int) -> Optional[cv2.VideoCapture]:
    """打开摄像头；Windows 下优先尝试 DirectShow 以降低启动延迟。"""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    for backend in backends:
        cap = None
        try:
            cap = cv2.VideoCapture(camera_index, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                return cap
        except cv2.error:
            # 驱动可能只支持另一种采集后端。
            pass
        if cap is not None:
            cap.release()
    return None


def bgr_to_photoimage(frame_bgr: np.ndarray, max_width: int, max_height: int) -> ImageTk.PhotoImage:
    """将 OpenCV BGR 帧按比例缩放为 Tkinter PhotoImage。"""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pil_img.thumbnail((max(1, max_width), max(1, max_height)), Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(pil_img)


def load_thumbnail_photoimage(path: Path, size=(156, 98)) -> Optional[ImageTk.PhotoImage]:
    """加载缩略图 PhotoImage（兼容中文路径）。"""
    frame = load_bgr_image(path)
    if frame is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    fitted = ImageOps.contain(pil_img, size, method=Image.Resampling.LANCZOS)
    return ImageTk.PhotoImage(fitted)


def _close_detector(detector: HandDetector) -> None:
    """模型销毁可能耗时数秒。在后台执行，不访问任何 Tk 对象。"""
    try:
        detector.close()
    except Exception:
        logging.exception("手部模型关闭失败")


class ProgressAlbumApp:
    """拼搭进度相册主窗口。"""

    def __init__(self, root: tk.Tk, config: Optional[AppConfig] = None) -> None:
        self.root = root
        self.config = config or AppConfig()

        self.root.title("拼搭进度相册")
        width = min(1160, self.root.winfo_screenwidth() - 40)
        height = min(810, self.root.winfo_screenheight() - 90)
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(850, 650)
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._export_job = None
        self._cleanup = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-close")
        self._model_close_job: Future | None = None
        self._closed = False
        self._sensitivity_var = tk.StringVar(value="标准")
        self._sensitivity_hint = tk.StringVar()

        self._cap: Optional[cv2.VideoCapture] = None
        self._detector: Optional[HandDetector] = None
        self._session: Optional[RecordingSession] = None
        self._is_recording: bool = False
        self._framing: FramingView | None = None
        self._area: Rect | None = None
        self._skipped = 0
        self._cover = None
        self._after_id: Optional[str] = None

        self._preview_image_ref: Optional[ImageTk.PhotoImage] = None
        self._thumb_refs: List[ImageTk.PhotoImage] = []
        self._thumb_cards: Dict[int, tk.Frame] = {}
        self._selected_photo_idx: Optional[int] = None

        self._camera_index_var = tk.StringVar(value=str(self.config.camera_index))
        self._show_landmarks_var = tk.BooleanVar(value=True)
        self._status_var = tk.StringVar(value="准备就绪")
        self._detail_var = tk.StringVar(value="先调整机位，或直接开始全画面记录。请在第一张照片保存后再拼搭。")
        self._count_var = tk.StringVar(value="已保存：0 张")
        self._folder_var = tk.StringVar(value="至少两张照片即可导出 GIF")

        self._build_ui()
        self._show_welcome()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Escape>", lambda _e: self._framing.cancel() if self._framing else None)
        self.root.bind("<Left>", lambda _e: self._step_review(-1))
        self.root.bind("<Right>", lambda _e: self._step_review(1))

    def _build_ui(self) -> None:
        paper, ink, green = "#F5F5EF", "#18322D", "#176854"
        font = "Microsoft YaHei UI"
        self.root.configure(bg=paper)
        self.root.option_add("*Font", (font, 10))
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=1)

        def button(parent, label, command, bg="#E3EAE5", fg=ink):
            return tk.Button(
                parent, text=label, command=command, bg=bg, fg=fg, relief=tk.FLAT,
                font=(font, 10, "bold"), activebackground="#C6E5D8", activeforeground=ink,
                disabledforeground="#899792", cursor="hand2", padx=13, pady=6, bd=0,
            )

        header = tk.Frame(self.root, bg=paper)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=22, pady=(16, 14))
        tk.Label(header, text="拼搭进度相册", font=(font, 18, "bold"), bg=paper, fg=ink).pack(side="left")
        self._export_btn = button(header, "导出 GIF", self._export, green, "white")
        self._export_btn.pack(side="right")
        self._history_btn = button(header, "载入相册", self._open_album)
        self._history_btn.pack(side="right", padx=10)
        self._open_dir_btn = button(header, "查看文件夹", self._open_session_folder)
        self._open_dir_btn.pack(side="right")
        self._open_dir_btn.configure(state=tk.DISABLED)

        preview = tk.Frame(self.root, bg="#172C29")
        preview.grid(row=1, column=0, sticky="nsew", padx=(22, 0))
        self._preview_label = tk.Label(
            preview, bd=0, bg="#172C29", fg="#E1EEE7", font=(font, 13), justify=tk.CENTER,
            text="固定摄像头，对准拼搭区域\n\n点击「开始记录」，移开双手拍摄底图",
        )
        self._preview_label.place(relwidth=1, relheight=1)
        self._preview_label.bind("<Configure>", self._resize_review)
        self._example = PROJECT_ROOT / "samples" / "示例相册"
        self._sample_btn = button(preview, "浏览示例相册", lambda: self._open_album(self._example))
        cover_path = self._example / "009.jpg"
        if cover_path.is_file():
            frame = load_bgr_image(cover_path)
            if frame is not None:
                self._cover = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        panel = tk.Frame(self.root, bg="white", width=285, padx=17, pady=14)
        panel.grid(row=1, column=1, sticky="nsew", padx=(14, 22))
        panel.pack_propagate(False)
        info = tk.Frame(panel, bg="#EBF4EF", padx=11, pady=8)
        info.pack(fill="x")
        self._status_label = tk.Label(
            info, textvariable=self._status_var, font=(font, 12, "bold"),
            fg=green, bg="#EBF4EF", anchor="w", wraplength=225, justify="left",
        )
        self._status_label.pack(fill="x")
        tk.Label(
            info, textvariable=self._detail_var, wraplength=225, anchor="nw",
            justify="left", fg="#405D52", bg="#EBF4EF", font=(font, 9),
        ).pack(fill="x", pady=(3, 0))

        actions = tk.Frame(panel, bg="white")
        actions.pack(side="bottom", fill="x")
        self._adjust_btn = button(actions, "调整机位", self._open_framing)
        self._adjust_btn.pack(fill="x", pady=(0, 6))
        self._start_btn = button(actions, "开始记录", self.start_recording, green, "white")
        self._stop_btn = button(actions, "停止记录", self.stop_recording, "#AC492F", "white")
        self._start_btn.pack(fill="x")
        self._stop_btn.configure(state=tk.DISABLED)
        settings = tk.Frame(panel, bg="white")
        settings.pack(side="bottom", fill="x", pady=(0, 12))
        tk.Label(settings, text="摄像头编号", bg="white", fg=ink).grid(row=0, column=0, sticky="w")
        self._cam_spin = ttk.Spinbox(
            settings, from_=0, to=10, width=7, textvariable=self._camera_index_var,
        )
        self._cam_spin.grid(row=0, column=1, sticky="e")
        settings.columnconfigure(1, weight=1)
        tk.Checkbutton(
            settings, text="预览时标注手部", variable=self._show_landmarks_var,
            fg=ink, bg="white", activebackground="white", highlightthickness=0,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(5, 12))
        tk.Label(settings, text="变化灵敏度", bg="white", fg=ink).grid(row=2, column=0, sticky="w")
        self._sensitivity_box = ttk.Combobox(
            settings, width=7, values=("精细", "标准", "稳健"), state="readonly",
            textvariable=self._sensitivity_var,
        )
        self._sensitivity_box.grid(row=2, column=1, sticky="e")
        self._sensitivity_box.bind("<<ComboboxSelected>>", self._change_sensitivity)
        tk.Label(
            settings, textvariable=self._sensitivity_hint, bg="white", fg="#516460",
            font=(font, 9), wraplength=243, justify="left",
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(5, 0))
        self._change_sensitivity()
        self._spacer = tk.Frame(panel, bg="white")
        self._spacer.pack(fill="both", expand=True)
        self._tip = tk.Frame(self._spacer, bg="white")
        self._tip.place(relx=0, rely=0.5, anchor="w", relwidth=1)
        tk.Label(self._tip, text="自动拍摄", fg=green, bg="white",
                 anchor="w", font=(font, 10, "bold")).pack(fill="x")
        tk.Label(self._tip, text="手离开约 1 秒后比较画面。\n有变化才会保存下一张。", fg="#536C61",
                 bg="white", anchor="w", justify="left", font=(font, 9)).pack(fill="x", pady=(4, 0))
        self._spacer.bind("<Configure>", self._fit_tip)

        strip = tk.Frame(self.root, bg=paper)
        self._strip = strip
        strip.grid(row=2, column=0, columnspan=2, sticky="ew", padx=22, pady=(12, 8))
        tk.Label(strip, textvariable=self._count_var, bg=paper, fg=ink, font=(font, 11, "bold")).pack(side="left")
        self._next_btn = button(strip, "下一张 →", lambda: self._step_review(1))
        self._next_btn.pack(side="right")
        self._prev_btn = button(strip, "← 上一张", lambda: self._step_review(-1))
        self._prev_btn.pack(side="right", padx=8)
        tk.Label(strip, textvariable=self._folder_var, bg=paper, fg="#536862", font=(font, 9)).pack(side="left", padx=16)
        album = tk.Frame(self.root, bg="#FFFFFF")
        self._album_bar = album
        album.grid(row=3, column=0, columnspan=2, sticky="ew", padx=22, pady=(0, 16))
        self._thumb_canvas = tk.Canvas(album, bg="white", highlightthickness=0, height=150)
        scrollbar = ttk.Scrollbar(album, orient="horizontal", command=self._thumb_canvas.xview)
        self._thumb_canvas.configure(xscrollcommand=scrollbar.set)
        scrollbar.pack(side="bottom", fill="x")
        self._thumb_canvas.pack(fill="both", expand=True)
        self._thumb_inner = tk.Frame(self._thumb_canvas, bg="white")
        self._thumb_canvas.create_window((0, 0), window=self._thumb_inner, anchor="nw")
        self._thumb_inner.bind(
            "<Configure>",
            lambda _e: self._thumb_canvas.configure(scrollregion=self._thumb_canvas.bbox("all")),
        )
        self._update_review_buttons()

        self._guide = tk.Frame(self.root, bg="white", padx=14, pady=13)
        self._guide.grid(row=2, column=0, columnspan=2, rowspan=2, sticky="ew", padx=22, pady=16)
        for i, (title, desc) in enumerate((
            ("调整机位", "固定镜头，可拖选桌面范围"),
            ("开始记录", "等待底图，撤手后自动拍照"),
            ("回看与导出", "停止后逐张回看，导出 GIF"),
        )):
            self._guide.columnconfigure(i, weight=1, uniform="steps")
            block = tk.Frame(self._guide, bg="white")
            block.grid(row=0, column=i, sticky="ew", padx=9)
            tk.Label(block, text=f"0{i+1}", bg="#E4F0E9", fg=green, padx=7, pady=7,
                     font=(font, 11, "bold")).pack(side="left", padx=(0, 10))
            tk.Label(block, text=title, bg="white", fg=ink,
                     anchor="w", font=(font, 10, "bold")).pack(fill="x")
            tk.Label(block, text=desc, bg="white", fg="#506B60",
                     anchor="w", font=(font, 9)).pack(fill="x")

    def _fit_tip(self, event):
        if event.height > self._tip.winfo_reqheight() + 12:
            self._tip.place(relx=0, rely=0.5, anchor="w", relwidth=1)
        else:
            self._tip.place_forget()

    def _show_welcome(self):
        self._strip.grid_remove()
        self._album_bar.grid_remove()
        self._guide.grid()
        self._preview_label.place_configure(height=-60 if self._cover is not None else 0)
        self._resize_review(None)

    def _show_album_bar(self):
        self._guide.grid_remove()
        self._preview_label.place_configure(height=0)
        self._strip.grid()
        self._album_bar.grid()
        self._sample_btn.place_forget()

    def _set_status_style(self, kind: str) -> None:
        palette = {"wait_leave": "#905504", "saved": "#176854", "skipped": "#745625", "error": "#B73725"}
        self._status_label.configure(fg=palette.get(kind, "#18322D"))

    def _change_sensitivity(self, _event=None) -> None:
        level = self._sensitivity_var.get()
        config = with_sensitivity(self.config, level)
        hint = {"精细": "适合小零件", "标准": "适合一般拼搭", "稳健": "减少小幅干扰"}[level]
        self._sensitivity_hint.set(f"{hint}，变化面积至少 {config.changed_area_ratio_threshold:.2%}")
        if self._is_recording:
            self._session.change_detector = build_scene_change_detector(config)

    def _resize_review(self, _event) -> None:
        if self._is_recording or self._framing is not None:
            return
        if self._selected_photo_idx is not None:
            self._show_photo_in_preview(self._session.photos[self._selected_photo_idx])
        elif self._cover is not None and self._guide.winfo_manager() == "grid":
            width, height = self._preview_label.winfo_width(), self._preview_label.winfo_height()
            if width < 100 or height < 100:
                return
            scaled = ImageOps.contain(self._cover, (min(800, width-56), height-36), Image.Resampling.LANCZOS)
            self._preview_image_ref = ImageTk.PhotoImage(scaled)
            self._preview_label.configure(image=self._preview_image_ref, text="", anchor="center", pady=0)
            self._sample_btn.place(relx=0.5, rely=1, y=-14, anchor="s")
            self._sample_btn.lift()

    def _open_album(self, folder: Optional[Path] = None) -> None:
        if folder is None:
            albums = self.config.albums_dir
            selected = filedialog.askdirectory(
                parent=self.root, title="选择含有编号照片的文件夹",
                initialdir=str(albums if albums.is_dir() else albums.parent),
            )
            if not selected:
                return
            folder = Path(selected)
        try:
            self.load_album(folder)
        except (OSError, ValueError) as exc:
            messagebox.showerror("载入相册失败", str(exc), parent=self.root)

    def load_album(self, folder: Path) -> None:
        if self._is_recording or self._framing or self._export_job is not None:
            return
        photos = read_album(folder)
        thumbnails = [load_thumbnail_photoimage(photo.path) for photo in photos]
        for photo, thumb in zip(photos, thumbnails):
            if thumb is None:
                raise ValueError(f"无法读取 {photo.path.name}，请检查原图。")
        session = RecordingSession(self.config.albums_dir)
        session.photos = photos
        session.session_dir = folder
        self._session = session
        self._show_album_bar()
        self._clear_thumbnails()
        for photo, thumb in zip(photos, thumbnails):
            self._append_thumbnail(photo, thumb)
        self._count_var.set(f"共 {len(photos)} 张")
        self._folder_var.set(folder.name[:32])
        self._open_dir_btn.configure(state=tk.NORMAL)
        self._set_status_style("idle")
        self._status_var.set("示例相册 · 彩纸小屋" if folder == self._example else "相册回看")
        self._on_thumbnail_click(0)

    def _export(self) -> None:
        if self._is_recording or self._framing or self._export_job is not None or not self._session:
            return
        folder = self._session.session_dir
        path = filedialog.asksaveasfilename(
            parent=self.root, title="导出拼搭过程", initialdir=str(folder),
            initialfile=f"{folder.name}.gif", filetypes=[("GIF 动图", "*.gif")],
            defaultextension=".gif",
        )
        if not path:
            return
        self._status_var.set("正在生成 GIF")
        self._start_btn.configure(state=tk.DISABLED)
        self._adjust_btn.configure(state=tk.DISABLED)
        self._history_btn.configure(state=tk.DISABLED)
        self._export_job = self._worker.submit(export_gif, self._session.photos.copy(), Path(path))
        self._update_review_buttons()
        self.root.after(100, self._finish_export)

    def _finish_export(self) -> None:
        if not self._export_job.done():
            self.root.after(100, self._finish_export)
            return
        job = self._export_job
        self._export_job = None
        self._history_btn.configure(state=tk.NORMAL)
        self._start_btn.configure(state=tk.NORMAL)
        self._adjust_btn.configure(state=tk.NORMAL)
        self._update_review_buttons()
        try:
            path = job.result()
        except Exception as exc:
            self._set_status_style("error")
            self._status_var.set("导出失败")
            messagebox.showerror("导出失败", str(exc), parent=self.root)
            return
        self._set_status_style("saved")
        self._status_var.set("GIF 已导出")
        messagebox.showinfo("导出完成", f"动图已保存到\n{path}", parent=self.root)

    def _clear_thumbnails(self) -> None:
        for widget in self._thumb_inner.winfo_children():
            widget.destroy()
        self._thumb_refs.clear()
        self._thumb_cards.clear()
        self._selected_photo_idx = None
        self._update_review_buttons()

    def _append_thumbnail(self, record: PhotoRecord, thumb_img=None) -> None:
        if thumb_img is None:
            thumb_img = load_thumbnail_photoimage(record.path)
        if thumb_img is None:
            return
        self._thumb_refs.append(thumb_img)

        card = tk.Frame(
            self._thumb_inner,
            bg="#F8FAFC",
            padx=6,
            pady=6,
            highlightthickness=2,
            highlightbackground="#E2E8F0",
            cursor="hand2",
        )
        card.pack(side=tk.LEFT, padx=6, pady=4)

        img_lbl = tk.Label(card, image=thumb_img, bg="#0F172A", width=156, height=98)
        img_lbl.pack()

        caption = tk.Label(
            card,
            text=f"{record.path.name}  ({record.captured_at})",
            font=("Microsoft YaHei UI", 8, "bold"),
            bg="#F8FAFC",
            fg="#334155",
        )
        caption.pack(pady=(4, 0))

        idx = record.index - 1
        self._thumb_cards[idx] = card
        for w in (card, img_lbl, caption):
            w.bind("<Button-1>", lambda _e, i=idx: self._on_thumbnail_click(i))

        if self._is_recording:
            self._thumb_inner.update_idletasks()
            self._thumb_canvas.configure(scrollregion=self._thumb_canvas.bbox("all"))
            self._thumb_canvas.xview_moveto(1.0)

    def _highlight_thumbnail(self, idx: Optional[int]) -> None:
        for i, card in self._thumb_cards.items():
            card.configure(highlightbackground="#176854" if i == idx else "#E2E8F0")
        if idx not in self._thumb_cards:
            return
        self._thumb_inner.update_idletasks()
        card = self._thumb_cards[idx]
        canvas = self._thumb_canvas
        width = max(1, self._thumb_inner.winfo_width())
        left = card.winfo_x() - 6
        right = left + card.winfo_width() + 12
        if left < canvas.canvasx(0):
            canvas.xview_moveto(left / width)
        elif right > canvas.canvasx(canvas.winfo_width()):
            canvas.xview_moveto((right - canvas.winfo_width()) / width)

    def _on_thumbnail_click(self, idx: int) -> None:
        if self._session is None or not (0 <= idx < len(self._session.photos)):
            return
        record = self._session.photos[idx]
        self._selected_photo_idx = idx
        self._highlight_thumbnail(idx)
        self._update_review_buttons()

        if self._is_recording:
            self._open_photo_popup(record)
        else:
            self._show_photo_in_preview(record)

    def _show_photo_in_preview(self, record: PhotoRecord) -> None:
        frame = load_bgr_image(record.path)
        if frame is None:
            self._preview_label.configure(image="", text="照片已移动或无法读取")
            return
        w = max(self._preview_label.winfo_width(), 1)
        h = max(self._preview_label.winfo_height(), 1)
        # 窄选区的回看图也按比例铺到可用空间，保留存照分辨率。
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if min(w, h) <= 1:
            return
        photo_img = ImageTk.PhotoImage(ImageOps.contain(pil, (w, h), Image.Resampling.LANCZOS))
        self._preview_image_ref = photo_img
        self._preview_label.configure(image=photo_img, text="")
        self._detail_var.set(f"第 {record.index} 张 / 共 {len(self._session.photos)} 张\n{record.path.name}    {record.captured_at}")

    def _open_photo_popup(self, record: PhotoRecord) -> None:
        frame = load_bgr_image(record.path)
        if frame is None:
            return
        win = tk.Toplevel(self.root)
        win.title(f"查看照片 - {record.path.name}")
        win.configure(bg="#0F172A")
        img = bgr_to_photoimage(frame, 900, 600)
        lbl = tk.Label(win, image=img, bg="#0F172A")
        lbl.image = img  # type: ignore[attr-defined]
        lbl.pack(padx=10, pady=10)

    def _step_review(self, delta: int) -> None:
        if self._is_recording or self._framing or self._session is None or not self._session.photos:
            return
        total = len(self._session.photos)
        if self._selected_photo_idx is None:
            new_idx = total - 1 if delta < 0 else 0
        else:
            new_idx = max(0, min(total - 1, self._selected_photo_idx + delta))
        self._on_thumbnail_click(new_idx)

    def _update_review_buttons(self) -> None:
        can_review = (
            not self._is_recording and self._framing is None
            and self._session is not None
            and len(self._session.photos) > 0
        )
        index = self._selected_photo_idx
        prev_ok = can_review and (index is None or index > 0)
        next_ok = can_review and (index is None or index < len(self._session.photos) - 1)
        can_export = can_review and len(self._session.photos) >= 2 and self._export_job is None
        self._prev_btn.configure(state=tk.NORMAL if prev_ok else tk.DISABLED)
        self._next_btn.configure(state=tk.NORMAL if next_ok else tk.DISABLED)
        self._export_btn.configure(state=tk.NORMAL if can_export else tk.DISABLED,
                                   bg="#176854" if can_export else "#E3EAE5")

    def _open_session_folder(self) -> None:
        if self._session is None or self._session.session_dir is None:
            return
        folder = self._session.session_dir
        if not folder.exists():
            messagebox.showwarning("目录不存在", f"未找到相册目录：{folder}")
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(folder))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except OSError as exc:
            messagebox.showerror("打开目录失败", f"无法打开相册目录：{folder}\n{exc}")

    def _get_camera(self) -> Optional[cv2.VideoCapture]:
        try:
            cam_idx = parse_camera_index(self._camera_index_var.get())
        except ValueError as exc:
            msg = str(exc)
            self._set_status_style("error")
            self._status_var.set("摄像头编号输入无效")
            self._detail_var.set(msg)
            messagebox.showerror("摄像头编号无效", msg)
            return

        cap = open_camera(cam_idx, self.config.camera_width, self.config.camera_height)
        if cap is None:
            msg = "无法打开摄像头，请检查连接或是否被其他程序占用。"
            self._set_status_style("error")
            self._status_var.set(msg)
            self._detail_var.set(f"尝试打开摄像头编号 {cam_idx} 失败。")
            messagebox.showerror("摄像头无法打开", msg)
            return

        return cap

    def _open_framing(self):
        if self._closed or self._is_recording or self._export_job or self._framing:
            return
        cap = self._get_camera()
        if cap is None:
            return
        self._framing = FramingView(self.root, cap, self._finish_framing, self.config.ui_poll_interval_ms)
        for btn in (self._history_btn, self._open_dir_btn, self._adjust_btn, self._start_btn):
            btn.configure(state=tk.DISABLED)
        self._update_review_buttons()
        self._framing.focus_set()

    def _finish_framing(self, cap, area):
        self._framing = None
        for btn in (self._history_btn, self._adjust_btn, self._start_btn):
            btn.configure(state=tk.NORMAL)
        if self._session and self._session.session_dir:
            self._open_dir_btn.configure(state=tk.NORMAL)
        self._update_review_buttons()
        self._resize_review(None)
        if cap is not None:
            self._begin_recording(cap, area)

    def start_recording(self) -> None:
        if self._closed or self._is_recording or self._export_job or self._framing:
            return
        cap = self._get_camera()
        if cap is not None:
            self._begin_recording(cap, None)

    def _begin_recording(self, cap, area: Rect | None):
        try:
            # 模型属于窗口，摄像头、计时状态和相册属于单次记录。
            if self._detector is None:
                self._detector = HandDetector(
                    self.config.model_path,
                    num_hands=self.config.max_num_hands,
                    min_hand_detection_confidence=self.config.min_hand_detection_confidence,
                    min_hand_presence_confidence=self.config.min_hand_presence_confidence,
                    min_tracking_confidence=self.config.min_tracking_confidence,
                )
        except Exception as exc:
            cap.release()
            self._set_status_style("error")
            self._status_var.set("手部检测模型加载失败")
            self._detail_var.set(str(exc))
            messagebox.showerror("模型加载失败", str(exc))
            return

        session = RecordingSession(
            self.config.albums_dir,
            baseline_stable_seconds=self.config.baseline_stable_seconds,
            hand_leave_stable_seconds=self.config.hand_leave_stable_seconds,
            result_banner_seconds=self.config.result_banner_seconds,
            change_detector=build_scene_change_detector(
                with_sensitivity(self.config, self._sensitivity_var.get())
            ),
        )
        try:
            session.start()
        except OSError as exc:
            self._retire_detector()
            cap.release()
            msg = f"无法创建相册目录（{self.config.albums_dir}）：{exc}"
            self._set_status_style("error")
            self._status_var.set("相册目录创建失败，请检查磁盘路径或写入权限")
            self._detail_var.set(msg)
            messagebox.showerror("相册目录创建失败", msg)
            return

        self._cap = cap
        self._session = session
        self._is_recording = True
        self._area = area
        self._skipped = 0
        self._show_album_bar()
        self._adjust_btn.pack_forget()
        self._preview_label.configure(image="", text="正在读取摄像头…")
        self._clear_thumbnails()
        self._update_counts()
        self._history_btn.configure(state=tk.DISABLED)
        self._start_btn.pack_forget()
        self._stop_btn.configure(state=tk.NORMAL)
        self._stop_btn.pack(fill="x")
        self._open_dir_btn.configure(state=tk.NORMAL)
        self._cam_spin.configure(state=tk.DISABLED)
        self._update_review_buttons()

        self._set_status_style("info")
        self._status_var.set("准备拍摄底图")
        self._detail_var.set(f"移开双手 {self.config.baseline_stable_seconds:g} 秒，拍摄第一张底图。")

        self._poll_frame()

    def _update_counts(self):
        self._count_var.set(f"已保存 {len(self._session.photos)} 张   ·   已跳过 {self._skipped} 次")
        scope = "框内拍摄" if self._area is not None else "全画面"
        self._folder_var.set(f"{scope}    {self._session.session_dir.name}")

    def _poll_frame(self) -> None:
        if not self._is_recording or self._cap is None or self._detector is None or self._session is None:
            return

        self._after_id = None
        try:
            self._read_and_display()
        except Exception as exc:
            # 推理异常后废弃该实例，下一轮重新加载。
            self._retire_detector()
            self.stop_recording()
            self._set_status_style("error")
            self._status_var.set("记录已中断")
            self._detail_var.set("已保留之前的照片。请检查摄像头或模型后重新开始。")
            messagebox.showerror("记录已中断", str(exc), parent=self.root)

    def _read_and_display(self) -> None:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            step = self._session.handle_read_failure()
            self._set_status_style("error")
            self._status_var.set(step.status_text)
            self._detail_var.set(step.detail_text)
            self._after_id = self.root.after(150, self._poll_frame)
            return

        detection = self._detector.detect(frame)
        # 在完整画面内识别手部，在未加标记的选区内比较并保存作品。
        raw = capture_area(frame, self._area)
        step = self._session.process_frame(raw, detection.hand_count)

        # 状态栏配色与文字更新
        self._status_var.set(step.status_text)
        self._detail_var.set(f"{step.detail_text}\n当前检测到 {detection.hand_count} 只手")
        if step.status_text == "已保存":
            self._set_status_style("saved")
        elif step.status_text == "桌面无明显变化，已跳过":
            self._set_status_style("skipped")
        elif step.status_text == "等待手离开":
            self._set_status_style("wait_leave")
        elif step.event in ("read_error", "save_error"):
            self._set_status_style("error")
        else:
            self._set_status_style("info")

        if step.event == "skipped":
            self._skipped += 1
            self._update_counts()
        if step.saved_photo is not None:
            self._update_counts()
            self._append_thumbnail(step.saved_photo)

        # 实时预览渲染（原图已用于存照与对比，这里仅在预览副本上绘制关键点）
        display_frame = (
            HandDetector.draw_landmarks(frame, detection)
            if self._show_landmarks_var.get()
            else frame
        )
        w = max(self._preview_label.winfo_width(), 1)
        h = max(self._preview_label.winfo_height(), 1)
        photo_img = bgr_to_photoimage(mark_area(display_frame, self._area), w, h)
        self._preview_image_ref = photo_img
        self._preview_label.configure(image=photo_img, text="")

        self._after_id = self.root.after(self.config.ui_poll_interval_ms, self._poll_frame)

    def _retire_detector(self) -> None:
        detector, self._detector = self._detector, None
        if detector is not None:
            self._model_close_job = self._cleanup.submit(_close_detector, detector)

    def _end_capture(self) -> None:
        """先取消下一帧，再释放本轮摄像头。普通停止保留空闲的手部模型。"""
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                logging.exception("摄像头释放失败")

    def stop_recording(self) -> None:
        if not self._is_recording:
            return
        self._is_recording = False
        self._end_capture()

        if self._session is not None:
            self._session.stop()

        self._history_btn.configure(state=tk.NORMAL)
        self._stop_btn.pack_forget()
        self._adjust_btn.pack(fill="x", pady=(0, 6))
        self._start_btn.pack(fill="x")
        self._stop_btn.configure(state=tk.DISABLED)
        self._cam_spin.configure(state=tk.NORMAL)
        self._update_review_buttons()

        photo_count = len(self._session.photos) if self._session is not None else 0
        self._set_status_style("idle")
        self._status_var.set("已停止记录")
        if photo_count > 0 and self._session is not None:
            self._detail_var.set(f"摄像头已释放，共保留 {photo_count} 张照片。点击下方缩略图或使用左右方向键即可回看。")
            self._on_thumbnail_click(photo_count - 1)
        else:
            self._detail_var.set("摄像头已释放，本次未保存照片。")
            self._preview_image_ref = None
            self._preview_label.configure(
                image="",
                text="已停止记录\n\n点击「开始记录」重新开启摄像头",
            )

            self._show_welcome()

    def _on_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._framing is not None:
            self._framing.close()
            self._framing = None
        self._is_recording = False
        self._end_capture()
        if self._session is not None:
            self._session.stop()
        self._retire_detector()
        self._cleanup.shutdown(wait=False)
        self._worker.shutdown(wait=False)
        self.root.destroy()


def run_gui(config: Optional[AppConfig] = None) -> None:
    """启动桌面应用主循环。"""
    root = tk.Tk()
    ProgressAlbumApp(root, config=config)
    root.mainloop()
