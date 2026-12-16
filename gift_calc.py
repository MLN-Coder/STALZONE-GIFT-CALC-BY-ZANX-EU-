import json
import os
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from tkinter import filedialog, messagebox, simpledialog

# Если запущено из глобального Python, но рядом есть .venv — перезапускаем через него (для RapidOCR)
if not getattr(sys, "frozen", False):
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _is_windowless = sys.executable.lower().endswith("pythonw.exe")
    _venv_exe = os.path.join(
        _script_dir,
        ".venv",
        "Scripts",
        "pythonw.exe" if _is_windowless else "python.exe",
    )
    if os.path.exists(_venv_exe) and os.path.normcase(sys.executable) != os.path.normcase(_venv_exe):
        subprocess.Popen([_venv_exe, os.path.abspath(__file__), *sys.argv[1:]])
        sys.exit(0)

import cv2
import numpy as np
from PIL import Image, ImageGrab, ImageTk

try:
    import onnxruntime as ort

    HAS_ORT = True
except ImportError:
    HAS_ORT = False

try:
    from rapidocr_onnxruntime import RapidOCR

    HAS_RAPIDOCR = True
except ImportError:
    HAS_RAPIDOCR = False

try:
    import pytesseract

    for _tess_path in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ):
        if os.path.exists(_tess_path):
            pytesseract.pytesseract.tesseract_cmd = _tess_path
            break
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False


AUTHOR_NAME = "ZANX"
APP_TITLE = f"Gift Calc by {AUTHOR_NAME}"
YOUTUBE_URL = "https://www.youtube.com/@zanx05"
DISCORD_URL = "https://discord.gg/xCAa5gwQ9u"

# Палитра: Чёрное стекло + однотонный белый неон
BG_VOID = "#050507"
BG_GLASS = "#0b0c10"
BG_GLASS_CARD = "#111319"
BG_GLASS_HOVER = "#1b1e28"
BG_INPUT = "#07080b"

GLASS_EDGE = "#262a35"
GLASS_SPECULAR = "#4b5366"
NEON_WHITE = "#ffffff"
NEON_SILVER = "#cbd5e1"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#7b8499"


def get_base_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = get_base_dir()
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "best.onnx")
DEBUG_DIR = os.path.join(BASE_DIR, "debug_crops")

GIFT_KEYS = ("huge", "big", "normal", "small", "modest")
TEMPLATE_DIRS = {k: os.path.join(BASE_DIR, "templates", k) for k in GIFT_KEYS}

LABELS = {
    "huge": "Огромный",
    "big": "Большой",
    "normal": "Обычный",
    "small": "Маленький",
    "modest": "Скромный",
}

GLYPHS = {
    "huge": "◆",
    "big": "◈",
    "normal": "◇",
    "small": "▪",
    "modest": "▫",
}

COLORS_HEX = {
    "huge": "#ffffff",
    "big": "#e2e8f0",
    "normal": "#cbd5e1",
    "small": "#94a3b8",
    "modest": "#768399",
}

COLORS_BGR = {
    "huge": (255, 255, 255),
    "big": (240, 232, 226),
    "normal": (225, 213, 203),
    "small": (195, 178, 162),
    "modest": (165, 145, 130),
}

MULTISCALE_FACTORS = (0.75, 0.85, 1.0, 1.15, 1.25, 1.33)


class YoloOnnxDetector:
    """Опциональный детектор подарков на базе YOLOv8/YOLO11 ONNX."""

    def __init__(self, model_path: str, input_size: int = 640):
        self.input_size = input_size
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def detect(
        self, img_bgr: np.ndarray, conf_thresh: float = 0.5, iou_thresh: float = 0.45
    ):
        ih, iw = img_bgr.shape[:2]
        size = self.input_size
        scale = min(size / iw, size / ih)
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        pad_x = (size - nw) / 2.0
        pad_y = (size - nh) / 2.0

        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        top, left = int(round(pad_y)), int(round(pad_x))
        canvas[top : top + nh, left : left + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})[0]
        preds = outputs[0].T

        boxes, scores, class_ids = [], [], []
        num_classes = min(len(GIFT_KEYS), preds.shape[1] - 4)

        for row in preds:
            cls_scores = row[4 : 4 + num_classes]
            cls_id = int(np.argmax(cls_scores))
            conf = float(cls_scores[cls_id])
            if conf < conf_thresh:
                continue

            cx, cy, w, h = row[:4]
            x1 = int(round(((cx - w / 2.0) - pad_x) / scale))
            y1 = int(round(((cy - h / 2.0) - pad_y) / scale))
            bw = int(round(w / scale))
            bh = int(round(h / scale))

            x1 = max(0, min(iw - 1, x1))
            y1 = max(0, min(ih - 1, y1))
            bw = max(1, min(iw - x1, bw))
            bh = max(1, min(ih - y1, bh))

            boxes.append([x1, y1, bw, bh])
            scores.append(conf)
            class_ids.append(cls_id)

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, iou_thresh)
        if len(indices) == 0:
            return []

        results = []
        for i in np.array(indices).flatten().tolist():
            x, y, w, h = boxes[i]
            results.append((scores[i], x, y, w, h, GIFT_KEYS[class_ids[i]]))
        return results


class GiftCalculatorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1240x800")
        self.root.configure(bg=BG_VOID)

        try:
            self.root.attributes("-alpha", 0.97)
        except Exception:
            pass

        self.current_pil_img = None
        self.preview_photo = None
        self.templates_cache = []
        self.yolo_detector = None
        self.is_scanning = False
        self._save_job = None
        self.brand_popup = None

        self.last_base_bgr = None
        self.last_slots = []
        self.preview_transform = (1.0, 0.0, 0.0)

        self.rapid_ocr = RapidOCR() if HAS_RAPIDOCR else None
        self._init_detector()

        self.price_vars = {k: tk.StringVar(value="0") for k in GIFT_KEYS}
        self.count_vars = {k: tk.StringVar(value="0") for k in GIFT_KEYS}
        self.subtotal_vars = {k: tk.StringVar(value="0") for k in GIFT_KEYS}
        self.total_var = tk.StringVar(value="0")
        self.threshold_var = tk.DoubleVar(value=0.75)
        self.multiscale_var = tk.BooleanVar(value=False)
        self.debug_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(
            value=f"Готов [{self._mode_label()}] | Вставьте скриншот (Ctrl+V)"
        )

        self._ensure_template_dirs()
        self._load_config()
        self._build_ui()
        self.reload_templates(silent=True)

        for k in GIFT_KEYS:
            self.price_vars[k].trace_add("write", self._on_price_change)
            self.count_vars[k].trace_add(
                "write", lambda *_: self.recalculate_totals()
            )
        self.threshold_var.trace_add("write", self._schedule_save_config)
        self.multiscale_var.trace_add("write", self._schedule_save_config)

        self.root.bind("<Control-v>", lambda _: self.paste_from_clipboard())
        self.root.bind("<Control-V>", lambda _: self.paste_from_clipboard())
        self.root.bind("<Button-1>", self._handle_global_click, add="+")
        self.recalculate_totals()

    def _init_detector(self):
        if HAS_ORT and os.path.exists(YOLO_MODEL_PATH):
            try:
                self.yolo_detector = YoloOnnxDetector(YOLO_MODEL_PATH)
            except Exception:
                self.yolo_detector = None

    def _mode_label(self) -> str:
        det_name = "YOLO AI" if self.yolo_detector else "Шаблоны"
        ocr_parts = []
        if self.rapid_ocr is not None:
            ocr_parts.append("RapidOCR")
        if HAS_TESSERACT:
            ocr_parts.append("Tesseract")
        ocr_name = "+".join(ocr_parts) if ocr_parts else "НЕТ OCR"
        return f"{det_name} | {ocr_name}"

    def _ensure_template_dirs(self):
        for path in TEMPLATE_DIRS.values():
            os.makedirs(path, exist_ok=True)

    def _load_config(self):
        if not os.path.exists(CONFIG_PATH):
            return
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            prices = data.get("prices", {})
            for k in GIFT_KEYS:
                if k in prices:
                    self.price_vars[k].set(str(prices[k]))
            if "threshold" in data:
                self.threshold_var.set(float(data["threshold"]))
            if "multiscale" in data:
                self.multiscale_var.set(bool(data["multiscale"]))
        except Exception:
            pass

    def _schedule_save_config(self, *_):
        if self._save_job is not None:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(400, self._save_config)

    def _save_config(self):
        self._save_job = None
        data = {
            "prices": {k: self.price_vars[k].get() for k in GIFT_KEYS},
            "threshold": round(self.threshold_var.get(), 2),
            "multiscale": self.multiscale_var.get(),
        }
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _on_price_change(self, *_):
        self.recalculate_totals()
        self._schedule_save_config()

    def _make_glass_btn(
        self,
        parent,
        text: str,
        command,
        glow_idle: str = "#474f63",
        glow_hover: str = NEON_WHITE,
        bg_normal: str = "#101218",
        bg_hover: str = "#1d212b",
        fg_normal: str = "#e2e8f0",
        fg_hover: str = NEON_WHITE,
        padx: int = 11,
        pady: int = 5,
        font=("Segoe UI", 9, "bold"),
    ) -> tk.Button:
        """Создаёт кнопку в стиле чёрного стекла с белым неоновым контуром."""
        wrapper = tk.Frame(
            parent,
            bg=bg_normal,
            highlightbackground=glow_idle,
            highlightcolor=glow_hover,
            highlightthickness=1,
        )
        btn = tk.Button(
            wrapper,
            text=text,
            command=command,
            bg=bg_normal,
            fg=fg_normal,
            activebackground=bg_hover,
            activeforeground=fg_hover,
            relief=tk.FLAT,
            bd=0,
            font=font,
            padx=padx,
            pady=pady,
            cursor="hand2",
        )
        btn.pack(fill=tk.BOTH, expand=True)

        def on_enter(_):
            btn.configure(bg=bg_hover, fg=fg_hover)
            wrapper.configure(highlightbackground=glow_hover, highlightthickness=2)

        def on_leave(_):
            btn.configure(bg=bg_normal, fg=fg_normal)
            wrapper.configure(highlightbackground=glow_idle, highlightthickness=1)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        btn._wrapper = wrapper
        return btn

    def _close_brand_popup(self):
        if self.brand_popup is not None:
            try:
                self.brand_popup.destroy()
            except Exception:
                pass
            self.brand_popup = None

    def _handle_global_click(self, event):
        if self.brand_popup is None:
            return
        try:
            w = event.widget
            if w == self.brand_btn or str(w).startswith(str(self.brand_popup)):
                return
        except Exception:
            pass
        self._close_brand_popup()

    def _toggle_brand_menu(self):
        if self.brand_popup is not None and self.brand_popup.winfo_exists():
            self._close_brand_popup()
            return

        popup = tk.Toplevel(self.root)
        popup.overrideredirect(True)
        popup.attributes("-topmost", True)
        try:
            popup.attributes("-alpha", 0.97)
        except Exception:
            pass

        popup.configure(bg=NEON_WHITE, padx=1, pady=1)

        inner = tk.Frame(popup, bg="#0a0b0f", padx=11, pady=10)
        inner.pack(fill=tk.BOTH, expand=True)

        header = tk.Frame(inner, bg="#0a0b0f")
        header.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            header,
            text=f"✦ {AUTHOR_NAME} • LINKS",
            bg="#0a0b0f",
            fg=NEON_WHITE,
            font=("Consolas", 9, "bold"),
        ).pack(side=tk.LEFT)

        tk.Frame(inner, bg=GLASS_EDGE, height=1).pack(fill=tk.X, pady=(0, 8))

        def open_link(url: str):
            self._close_brand_popup()
            webbrowser.open(url)

        def copy_discord():
            self.root.clipboard_clear()
            self.root.clipboard_append(DISCORD_URL)
            self.root.update()
            self._close_brand_popup()
            self.status_var.set("Ссылка на Discord скопирована в буфер!")

        yt_btn = self._make_glass_btn(
            inner,
            text="▶  YouTube  (@zanx05)",
            command=lambda: open_link(YOUTUBE_URL),
            glow_idle="#525a6e",
            glow_hover=NEON_WHITE,
            bg_normal="#11131a",
            bg_hover="#1e222e",
            fg_normal="#f1f5f9",
            padx=12,
            pady=6,
        )
        yt_btn._wrapper.pack(fill=tk.X, pady=(0, 6))

        dc_btn = self._make_glass_btn(
            inner,
            text="◈  Discord  (Канал ZANX)",
            command=lambda: open_link(DISCORD_URL),
            glow_idle="#525a6e",
            glow_hover=NEON_WHITE,
            bg_normal="#11131a",
            bg_hover="#1e222e",
            fg_normal="#f1f5f9",
            padx=12,
            pady=6,
        )
        dc_btn._wrapper.pack(fill=tk.X, pady=(0, 6))

        cp_btn = self._make_glass_btn(
            inner,
            text="⧉  Скопировать Discord",
            command=copy_discord,
            glow_idle="#363c4d",
            glow_hover=NEON_WHITE,
            bg_normal="#0c0e13",
            bg_hover="#181b24",
            fg_normal=NEON_SILVER,
            padx=12,
            pady=5,
            font=("Segoe UI", 8, "bold"),
        )
        cp_btn._wrapper.pack(fill=tk.X)

        popup.update_idletasks()
        pw = popup.winfo_reqwidth()
        bx = self.brand_btn._wrapper.winfo_rootx()
        bw = self.brand_btn._wrapper.winfo_width()
        by = self.brand_btn._wrapper.winfo_rooty()
        bh = self.brand_btn._wrapper.winfo_height()

        pos_x = max(8, bx + bw - pw)
        pos_y = by + bh + 6
        popup.geometry(f"+{pos_x}+{pos_y}")
        popup.bind("<Escape>", lambda _: self._close_brand_popup())
        self.brand_popup = popup

    def _build_ui(self):
        top_bar = tk.Frame(self.root, bg=BG_GLASS, pady=9, padx=12)
        top_bar.pack(fill=tk.X)

        tk.Frame(self.root, bg="#d8e0ee", height=1).pack(fill=tk.X)

        b_open = self._make_glass_btn(
            top_bar, "Загрузить файл", self.open_file
        )
        b_open._wrapper.pack(side=tk.LEFT, padx=(0, 7))

        b_paste = self._make_glass_btn(
            top_bar, "Вставить (Ctrl+V)", self.paste_from_clipboard
        )
        b_paste._wrapper.pack(side=tk.LEFT, padx=(0, 7))

        self.scan_btn = self._make_glass_btn(
            top_bar,
            "Пересчитать скан",
            self.run_detection,
            glow_idle="#8a96ad",
            bg_normal="#151821",
            bg_hover="#232836",
            fg_normal=NEON_WHITE,
        )
        self.scan_btn._wrapper.pack(side=tk.LEFT, padx=(0, 7))

        b_reload = self._make_glass_btn(
            top_bar, "Обновить шаблоны", self.reload_templates
        )
        b_reload._wrapper.pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(
            top_bar,
            text="Точность:",
            bg=BG_GLASS,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)
        tk.Scale(
            top_bar,
            from_=0.55,
            to=0.95,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            variable=self.threshold_var,
            bg=BG_GLASS,
            fg=NEON_WHITE,
            activebackground=NEON_WHITE,
            troughcolor="#1a1d26",
            highlightthickness=0,
            length=105,
        ).pack(side=tk.LEFT, padx=4)

        chk_style = {
            "bg": BG_GLASS,
            "fg": NEON_SILVER,
            "selectcolor": "#161922",
            "activebackground": BG_GLASS,
            "activeforeground": NEON_WHITE,
            "font": ("Segoe UI", 9),
            "cursor": "hand2",
        }
        tk.Checkbutton(
            top_bar,
            text="Автомасштаб",
            variable=self.multiscale_var,
            **chk_style,
        ).pack(side=tk.LEFT, padx=(8, 0))
        tk.Checkbutton(
            top_bar,
            text="Сохранять кропы",
            variable=self.debug_var,
            **chk_style,
        ).pack(side=tk.LEFT, padx=(8, 0))

        self.brand_btn = self._make_glass_btn(
            top_bar,
            text=f"✦ by {AUTHOR_NAME} ▾",
            command=self._toggle_brand_menu,
            glow_idle=NEON_WHITE,
            glow_hover=NEON_WHITE,
            bg_normal="#141720",
            bg_hover="#222634",
            fg_normal=NEON_WHITE,
            padx=13,
            pady=5,
            font=("Segoe UI", 9, "bold"),
        )
        self.brand_btn._wrapper.pack(side=tk.RIGHT)

        tk.Frame(self.root, bg=GLASS_EDGE, height=1).pack(
            side=tk.BOTTOM, fill=tk.X
        )
        status_bar = tk.Frame(self.root, bg=BG_GLASS, pady=5, padx=12)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Label(
            status_bar,
            textvariable=self.status_var,
            bg=BG_GLASS,
            fg=NEON_SILVER,
            font=("Consolas", 9),
            anchor="w",
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(
            status_bar,
            text=f"BLACK GLASS • {APP_TITLE}",
            bg=BG_GLASS,
            fg="#626a7d",
            font=("Consolas", 8, "bold"),
        ).pack(side=tk.RIGHT)

        main = tk.Frame(self.root, bg=BG_VOID)
        main.pack(fill=tk.BOTH, expand=True, padx=12, pady=10)

        left_frame = tk.Frame(
            main,
            bg="#08090d",
            highlightbackground=GLASS_SPECULAR,
            highlightthickness=1,
        )
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        tk.Frame(left_frame, bg="#6e778c", height=1).pack(fill=tk.X)

        self.preview_label = tk.Label(
            left_frame,
            text=f"✦ {APP_TITLE} ✦\n\n"
            "Вставьте скриншот инвентаря или обмена (Ctrl+V)\n\n"
            "Шаблоны слотов: templates/huge | big | normal | small | modest\n"
            "Клик по обведённому слоту позволяет поправить цифру вручную.",
            bg="#08090d",
            fg=TEXT_MUTED,
            font=("Segoe UI", 11),
            justify=tk.CENTER,
            cursor="hand2",
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 6))
        self.preview_label.bind("<Button-1>", self._on_preview_click)

        log_wrap = tk.Frame(
            left_frame,
            bg=BG_INPUT,
            highlightbackground=GLASS_EDGE,
            highlightthickness=1,
        )
        log_wrap.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.log_text = tk.Text(
            log_wrap,
            height=7,
            bg=BG_INPUT,
            fg="#e2e8f0",
            font=("Consolas", 9),
            relief=tk.FLAT,
            padx=10,
            pady=6,
            state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.X)

        right_frame = tk.Frame(
            main,
            bg=BG_GLASS,
            width=340,
            padx=14,
            pady=12,
            highlightbackground=GLASS_SPECULAR,
            highlightthickness=1,
        )
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        right_frame.pack_propagate(False)

        right_header = tk.Frame(right_frame, bg=BG_GLASS)
        right_header.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            right_header,
            text="ЦЕНА И КОЛИЧЕСТВО",
            bg=BG_GLASS,
            fg=NEON_WHITE,
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT)

        for key in GIFT_KEYS:
            accent = COLORS_HEX[key]
            card = tk.Frame(
                right_frame,
                bg=BG_GLASS_CARD,
                highlightbackground=GLASS_EDGE,
                highlightthickness=1,
            )
            card.pack(fill=tk.X, pady=(0, 6))

            tk.Frame(card, bg="#3a404f", height=1).pack(fill=tk.X)

            card_body = tk.Frame(card, bg=BG_GLASS_CARD, padx=10, pady=6)
            card_body.pack(fill=tk.X)

            header = tk.Frame(card_body, bg=BG_GLASS_CARD)
            header.pack(fill=tk.X, pady=(0, 3))
            tk.Label(
                header,
                text=GLYPHS[key],
                bg=BG_GLASS_CARD,
                fg=accent,
                font=("Segoe UI", 10, "bold"),
            ).pack(side=tk.LEFT, padx=(0, 6))
            tk.Label(
                header,
                text=LABELS[key],
                bg=BG_GLASS_CARD,
                fg=TEXT_PRIMARY,
                font=("Segoe UI", 10, "bold"),
            ).pack(side=tk.LEFT)
            tk.Label(
                header,
                textvariable=self.subtotal_vars[key],
                bg=BG_GLASS_CARD,
                fg=accent,
                font=("Consolas", 10, "bold"),
            ).pack(side=tk.RIGHT)

            row = tk.Frame(card_body, bg=BG_GLASS_CARD)
            row.pack(fill=tk.X)

            tk.Label(
                row,
                text="Цена / шт:",
                bg=BG_GLASS_CARD,
                fg=TEXT_MUTED,
                font=("Segoe UI", 8),
            ).grid(row=0, column=0, sticky="w")
            tk.Entry(
                row,
                textvariable=self.price_vars[key],
                bg=BG_INPUT,
                fg=TEXT_PRIMARY,
                insertbackground=NEON_WHITE,
                highlightbackground="#222633",
                highlightcolor=NEON_WHITE,
                highlightthickness=1,
                relief=tk.FLAT,
                font=("Consolas", 10),
                width=13,
            ).grid(row=1, column=0, sticky="w", padx=(0, 12), ipady=2)

            tk.Label(
                row,
                text="Всего (шт):",
                bg=BG_GLASS_CARD,
                fg=TEXT_MUTED,
                font=("Segoe UI", 8),
            ).grid(row=0, column=1, sticky="w")
            tk.Entry(
                row,
                textvariable=self.count_vars[key],
                bg=BG_INPUT,
                fg=accent,
                insertbackground=NEON_WHITE,
                highlightbackground="#222633",
                highlightcolor=NEON_WHITE,
                highlightthickness=1,
                relief=tk.FLAT,
                font=("Consolas", 10, "bold"),
                width=11,
            ).grid(row=1, column=1, sticky="w", ipady=2)

        total_card = tk.Frame(
            right_frame,
            bg="#0e1017",
            padx=14,
            pady=11,
            highlightbackground=NEON_WHITE,
            highlightthickness=2,
        )
        total_card.pack(fill=tk.X, side=tk.BOTTOM, pady=(6, 0))

        tk.Label(
            total_card,
            text="ИТОГОВАЯ СУММА:",
            bg="#0e1017",
            fg=NEON_SILVER,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")
        tk.Label(
            total_card,
            textvariable=self.total_var,
            bg="#0e1017",
            fg=NEON_WHITE,
            font=("Consolas", 20, "bold"),
        ).pack(anchor="w", pady=(2, 8))

        self.copy_btn = self._make_glass_btn(
            total_card,
            text="⧉  Копировать сумму",
            command=self.copy_total,
            glow_idle=NEON_WHITE,
            glow_hover=NEON_WHITE,
            bg_normal="#181c26",
            bg_hover="#282e3d",
            fg_normal=NEON_WHITE,
            pady=6,
            font=("Segoe UI", 10, "bold"),
        )
        self.copy_btn._wrapper.pack(fill=tk.X)

    def copy_total(self):
        value = self.total_var.get().replace(" ", "")
        self.root.clipboard_clear()
        self.root.clipboard_append(value)
        self.root.update()
        self.copy_btn.configure(text="✓  Скопировано!")
        self.root.after(
            1200, lambda: self.copy_btn.configure(text="⧉  Копировать сумму")
        )

    def _set_log(self, text: str):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.insert(tk.END, text)
        self.log_text.configure(state=tk.DISABLED)

    def open_file(self):
        path = filedialog.askopenfilename(
            title="Выберите скриншот",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.webp")],
        )
        if not path:
            return
        try:
            self.current_pil_img = Image.open(path).convert("RGB")
            self.status_var.set(f"Загружен: {os.path.basename(path)}")
            self.run_detection()
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть файл:\n{e}")

    def paste_from_clipboard(self):
        data = ImageGrab.grabclipboard()
        if isinstance(data, Image.Image):
            self.current_pil_img = data.convert("RGB")
            self.status_var.set("Скриншот вставлен из буфера")
            self.run_detection()
        elif isinstance(data, list) and data:
            try:
                self.current_pil_img = Image.open(data[0]).convert("RGB")
                self.status_var.set(
                    f"Вставлен файл: {os.path.basename(data[0])}"
                )
                self.run_detection()
            except Exception:
                self.status_var.set("В буфере нет изображения")
        else:
            self.status_var.set("В буфере обмена нет картинки")

    # ------------------ ПОИСК ИКОНОК ПОДАРКОВ ------------------

    def _make_template_mask(self, h: int, w: int, category: str) -> np.ndarray:
        mask = np.full((h, w), 255, dtype=np.uint8)
        top_h = int(h * (0.25 if category in ("huge", "big") else 0.38))
        right_w = int(w * 0.50)
        bot_h = int(h * (0.20 if category in ("huge", "big") else 0.32))
        left_w = int(w * 0.55)
        mask[0:top_h, w - right_w : w] = 0
        mask[h - bot_h : h, 0:left_w] = 0
        return mask

    def reload_templates(self, silent: bool = False):
        self._init_detector()
        templates = []
        valid_ext = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        for category, folder in TEMPLATE_DIRS.items():
            if not os.path.isdir(folder):
                continue
            for fname in os.listdir(folder):
                if not fname.lower().endswith(valid_ext):
                    continue
                fpath = os.path.join(folder, fname)
                try:
                    pil_tmpl = Image.open(fpath).convert("RGB")
                    bgr_tmpl = cv2.cvtColor(
                        np.array(pil_tmpl), cv2.COLOR_RGB2BGR
                    )
                    mask = self._make_template_mask(
                        bgr_tmpl.shape[0], bgr_tmpl.shape[1], category
                    )
                    templates.append((category, bgr_tmpl, mask))
                except Exception:
                    continue
        self.templates_cache = templates
        if not silent:
            self.status_var.set(
                f"Обновлено [{self._mode_label()}] | Шаблонов: {len(templates)}"
            )

    def _color_similarity(
        self, crop_bgr: np.ndarray, tmpl_bgr: np.ndarray, mask: np.ndarray
    ) -> float:
        valid = mask > 0
        if not np.any(valid):
            return 1.0
        mean_crop = crop_bgr[valid].mean(axis=0)
        mean_tmpl = tmpl_bgr[valid].mean(axis=0)
        bgr_dist = float(np.linalg.norm(mean_crop - mean_tmpl)) / 441.67
        return max(0.0, 1.0 - bgr_dist * 1.4)

    def _nms(self, detections, iou_thresh=0.35):
        detections.sort(key=lambda d: d[0], reverse=True)
        kept = []
        for det in detections:
            _, x1, y1, w1, h1, _ = det
            overlap = False
            for _, x2, y2, w2, h2, _ in kept:
                ix1, iy1 = max(x1, x2), max(y1, y2)
                ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = (w1 * h1) + (w2 * h2) - inter
                if union > 0 and (inter / union) > iou_thresh:
                    overlap = True
                    break
            if not overlap:
                kept.append(det)
        return kept

    # -------------------- ТОЧНОЕ ЧТЕНИЕ ЦИФР В УГЛУ СЛОТА --------------------

    def _parse_pure_digits(self, raw_text: str) -> int | None:
        cleaned = re.sub(r"[^0-9a-zA-Z]", "", raw_text.strip())
        if not cleaned:
            return None
        cleaned = re.sub(r"^[xX]+|[xX]+$", "", cleaned)
        digit_like = (
            cleaned.replace("O", "0")
            .replace("o", "0")
            .replace("D", "0")
            .replace("I", "1")
            .replace("l", "1")
            .replace("i", "1")
            .replace("Z", "2")
            .replace("z", "2")
            .replace("S", "5")
            .replace("s", "5")
            .replace("b", "6")
            .replace("G", "6")
            .replace("B", "8")
        )
        m = re.match(r"^(\d{1,5})$", digit_like)
        if m:
            val = int(m.group(1))
            return val if val > 0 else None
        nums = re.findall(r"\d{1,5}", digit_like)
        if nums:
            val = int(nums[0])
            return val if val > 0 else None
        return None

    def _prepare_ocr_patch(
        self, dark_on_white: np.ndarray, target_digit_h: int = 44
    ) -> np.ndarray | None:
        ink = dark_on_white < 165
        if np.count_nonzero(ink) < 12:
            return None
        ys, xs = np.where(ink)
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bh = y2 - y1 + 1
        bw = x2 - x1 + 1
        if bh < 8 or bw < 4:
            return None

        tight = dark_on_white[y1 : y2 + 1, x1 : x2 + 1]
        scale = float(target_digit_h) / float(bh)
        nw = max(6, int(round(bw * scale)))
        resized = cv2.resize(
            tight, (nw, target_digit_h), interpolation=cv2.INTER_CUBIC
        )
        return cv2.copyMakeBorder(
            resized, 18, 18, 22, 22, cv2.BORDER_CONSTANT, value=255
        )

    def _run_rapid_rec(self, img_gray: np.ndarray) -> tuple[str, float]:
        if self.rapid_ocr is None:
            return "", 0.0
        res, _ = self.rapid_ocr(
            img_gray, use_det=False, use_cls=False, use_rec=True
        )
        if not res:
            return "", 0.0
        texts, confs = [], []
        for item in res:
            if isinstance(item, (list, tuple)):
                if len(item) >= 2 and isinstance(item[0], str):
                    texts.append(item[0])
                    confs.append(float(item[1]))
                elif len(item) >= 3 and isinstance(item[1], str):
                    texts.append(item[1])
                    confs.append(float(item[2]))
        if not texts:
            return "", 0.0
        return "".join(texts), float(np.mean(confs))

    def _run_tesseract_digits(self, img_gray: np.ndarray, num_chars: int) -> list[str]:
        if not HAS_TESSERACT:
            return []
        results = []
        psms = (10, 8) if num_chars == 1 else (7, 8)
        for psm in psms:
            try:
                cfg = f"--psm {psm} --oem 3 -c tessedit_char_whitelist=0123456789"
                out = pytesseract.image_to_string(img_gray, config=cfg).strip()
                if out:
                    results.append(out)
            except Exception:
                continue
        return results

    def _read_stack_count(
        self,
        img_bgr: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        category: str,
        debug_idx: int | None = None,
    ) -> tuple[int, str]:
        if self.rapid_ocr is None and not HAS_TESSERACT:
            raise RuntimeError(
                "Не установлен OCR! Выполните: pip install rapidocr-onnxruntime"
            )

        # Для 2x2 подарков (huge/big) сдвигаем левую границу на 0.62*w,
        # чтобы не задевать золотой бант в центре верхней части коробки
        if category in ("huge", "big"):
            y1 = y + 2
            y2 = y + int(h * 0.17)
            x1 = x + int(w * 0.62)
            x2 = x + w - 2
        elif category == "modest":
            y1 = y + 2
            y2 = y + int(h * 0.34)
            x1 = x + int(w * 0.42)
            x2 = x + w - 2
        else:
            y1 = y + 2
            y2 = y + int(h * 0.34)
            x1 = x + int(w * 0.48)
            x2 = x + w - 2

        ih, iw = img_bgr.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(iw, x2)
        y2 = min(ih, y2)

        crop = img_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return 1, "empty"

        up = cv2.resize(crop, None, fx=5.0, fy=5.0, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
        s_ch = hsv[:, :, 1].astype(np.float32)
        v_ch = hsv[:, :, 2].astype(np.float32)

        v_hi = float(np.percentile(v_ch, 99))
        v_bg = float(np.percentile(v_ch, 40))
        if v_hi - v_bg < 28.0:
            return 1, "одиночный (нет цифр)"

        whiteness = v_ch - 0.85 * s_ch
        w_lo = float(np.percentile(whiteness, 40))
        w_hi = float(np.percentile(whiteness, 99))
        if w_hi - w_lo < 22.0:
            return 1, "одиночный (низкий контраст)"

        norm_white = np.clip(
            (whiteness - w_lo) / (w_hi - w_lo) * 255.0, 0, 255
        ).astype(np.uint8)

        _, bin_text = cv2.threshold(norm_white, 155, 255, cv2.THRESH_BINARY)
        uh, uw = bin_text.shape

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_text)
        blobs = []
        for lbl in range(1, num_labels):
            bx, by, bw, bh, area = stats[lbl]
            if area < 35:
                continue
            if (by <= 1 and bw > bh * 2.2) or (bx + bw >= uw - 1 and bh > bw * 2.5):
                continue
            if not (uh * 0.18 <= bh <= uh * 0.90 and bw >= 5):
                continue
            if bw > uw * 0.85:
                continue
            blobs.append((int(bx), int(by), int(bw), int(bh)))

        if not blobs:
            return 1, "одиночный (нет символов)"

        blobs.sort(key=lambda b: b[0])
        anchor = blobs[-1]
        anchor_cy = anchor[1] + anchor[3] / 2.0

        # Собираем символы справа налево от якоря ('x'), обрывая при большом разрыве,
        # чтобы случайные блики левее числа не приклеивались к стаку
        same_row = [
            b
            for b in blobs
            if abs((b[1] + b[3] / 2.0) - anchor_cy) <= max(12.0, anchor[3] * 0.55)
        ]
        same_row.sort(key=lambda b: b[0])

        line_blobs = [same_row[-1]]
        max_gap = max(14.0, anchor[3] * 0.85)
        for cand in reversed(same_row[:-1]):
            right_neighbor = line_blobs[0]
            gap = right_neighbor[0] - (cand[0] + cand[2])
            if gap > max_gap:
                break
            line_blobs.insert(0, cand)

        digit_blobs = list(line_blobs)
        if len(line_blobs) >= 2:
            last = line_blobs[-1]
            prev_heights = [b[3] for b in line_blobs[:-1]]
            max_digit_h = max(prev_heights)
            if last[3] <= max_digit_h * 0.90 and 0.55 <= (last[2] / float(last[3])) <= 1.45:
                digit_blobs = line_blobs[:-1]

            # Отфильтровываем слева символы, заметно отличающиеся по высоте от цифр
            if len(digit_blobs) >= 2:
                ref_h = float(np.median([b[3] for b in digit_blobs]))
                filtered = [
                    b for b in digit_blobs if 0.80 * ref_h <= b[3] <= 1.22 * ref_h
                ]
                if filtered:
                    digit_blobs = filtered

        num_digit_blobs = len(digit_blobs)

        pad = 6
        dx1 = max(0, min(b[0] for b in digit_blobs) - pad)
        dy1 = max(0, min(b[1] for b in digit_blobs) - pad)
        dx2 = min(uw, max(b[0] + b[2] for b in digit_blobs) + pad)
        dy2 = min(uh, max(b[1] + b[3] for b in digit_blobs) + pad)

        variants = []

        v_bin = self._prepare_ocr_patch(cv2.bitwise_not(bin_text[dy1:dy2, dx1:dx2]))
        if v_bin is not None:
            variants.append(("bin", v_bin))

        v_hsv = self._prepare_ocr_patch(cv2.bitwise_not(norm_white[dy1:dy2, dx1:dx2]))
        if v_hsv is not None:
            variants.append(("hsv", v_hsv))

        sub_gray = gray[dy1:dy2, dx1:dx2]
        g_lo = float(np.percentile(sub_gray, 30))
        g_hi = float(np.percentile(sub_gray, 98))
        if g_hi - g_lo >= 20.0:
            norm_g = np.clip(
                (sub_gray - g_lo) / (g_hi - g_lo) * 255.0, 0, 255
            ).astype(np.uint8)
            v_gray = self._prepare_ocr_patch(cv2.bitwise_not(norm_g))
            if v_gray is not None:
                variants.append(("gray", v_gray))

        if debug_idx is not None:
            cv2.imwrite(
                os.path.join(DEBUG_DIR, f"{debug_idx:02d}_{category}_1_crop.png"),
                crop,
            )
            for vname, vimg in variants:
                cv2.imwrite(
                    os.path.join(
                        DEBUG_DIR, f"{debug_idx:02d}_{category}_2_{vname}.png"
                    ),
                    vimg,
                )

        votes: dict[int, float] = {}
        raw_log = []

        for vname, vimg in variants:
            if self.rapid_ocr is not None:
                txt, conf = self._run_rapid_rec(vimg)
                if txt:
                    val = self._parse_pure_digits(txt)
                    if val is not None and conf >= 0.45:
                        votes[val] = votes.get(val, 0.0) + conf * 1.3
                        raw_log.append(f"R-{vname}:'{txt}'({conf:.2f})")

            if HAS_TESSERACT:
                for p_idx, ttxt in enumerate(
                    self._run_tesseract_digits(vimg, num_digit_blobs)
                ):
                    tval = self._parse_pure_digits(ttxt)
                    if tval is not None:
                        w_vote = 0.90 if p_idx == 0 else 0.75
                        votes[tval] = votes.get(tval, 0.0) + w_vote
                        raw_log.append(f"T-{vname}:'{ttxt}'")

        if not votes:
            return 1, "не распознано -> 1"

        best_val = max(votes.items(), key=lambda kv: kv[1])[0]
        return best_val, ", ".join(raw_log[:4])

    # -------------------------------------------------------------------------

    def run_detection(self):
        if self.current_pil_img is None or self.is_scanning:
            return

        if self.yolo_detector is None and not self.templates_cache:
            img_bgr = cv2.cvtColor(
                np.array(self.current_pil_img), cv2.COLOR_RGB2BGR
            )
            self.status_var.set("Нет шаблонов в папке templates/!")
            self._show_preview(img_bgr)
            return

        self.is_scanning = True
        self.scan_btn.configure(state=tk.DISABLED)
        self.status_var.set(f"Сканирование [{self._mode_label()}]...")

        img_copy = self.current_pil_img.copy()
        threshold = self.threshold_var.get()
        use_multiscale = self.multiscale_var.get()
        save_debug = self.debug_var.get()
        templates_snapshot = list(self.templates_cache)

        thread = threading.Thread(
            target=self._detection_worker,
            args=(
                img_copy,
                threshold,
                use_multiscale,
                save_debug,
                templates_snapshot,
            ),
            daemon=True,
        )
        thread.start()

    def _detection_worker(
        self,
        pil_img,
        threshold: float,
        use_multiscale: bool,
        save_debug: bool,
        templates,
    ):
        if save_debug:
            shutil.rmtree(DEBUG_DIR, ignore_errors=True)
            os.makedirs(DEBUG_DIR, exist_ok=True)

        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        ih, iw = img_bgr.shape[:2]

        if self.yolo_detector is not None:
            final_detections = self.yolo_detector.detect(
                img_bgr, conf_thresh=threshold
            )
        else:
            scales = MULTISCALE_FACTORS if use_multiscale else (1.0,)
            raw_detections = []
            for category, tmpl, mask in templates:
                base_h, base_w = tmpl.shape[:2]
                for scale in scales:
                    if scale == 1.0:
                        cur_tmpl, cur_mask = tmpl, mask
                    else:
                        nw = max(12, int(base_w * scale))
                        nh = max(12, int(base_h * scale))
                        cur_tmpl = cv2.resize(
                            tmpl, (nw, nh), interpolation=cv2.INTER_AREA
                        )
                        cur_mask = cv2.resize(
                            mask, (nw, nh), interpolation=cv2.INTER_NEAREST
                        )

                    th, tw = cur_tmpl.shape[:2]
                    if th > ih or tw > iw:
                        continue

                    res = cv2.matchTemplate(
                        img_bgr, cur_tmpl, cv2.TM_CCOEFF_NORMED, mask=cur_mask
                    )
                    res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                    ys, xs = np.where(res >= threshold)
                    for y, x in zip(ys, xs):
                        shape_score = float(res[y, x])
                        crop_slot = img_bgr[y : y + th, x : x + tw]
                        color_score = self._color_similarity(
                            crop_slot, cur_tmpl, cur_mask
                        )
                        if color_score < 0.45:
                            continue
                        combined = 0.85 * shape_score + 0.15 * color_score
                        raw_detections.append(
                            (combined, int(x), int(y), tw, th, category)
                        )
            final_detections = self._nms(raw_detections)

        final_detections.sort(key=lambda d: (d[2] // 25, d[1]))
        slots_data = []
        error_msg = None

        try:
            for idx, (score, x, y, w, h, cat) in enumerate(
                final_detections, start=1
            ):
                dbg = idx if save_debug else None
                qty, raw_info = self._read_stack_count(
                    img_bgr, x, y, w, h, cat, dbg
                )
                slots_data.append(
                    {
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h,
                        "cat": cat,
                        "score": score,
                        "qty": qty,
                        "raw": raw_info,
                    }
                )
        except Exception as e:
            error_msg = str(e)

        self.root.after(
            0, self._finish_detection, img_bgr, slots_data, error_msg
        )

    def _finish_detection(self, img_bgr, slots_data, error_msg):
        self.is_scanning = False
        self.scan_btn.configure(state=tk.NORMAL)

        if error_msg:
            self.status_var.set(f"Ошибка OCR: {error_msg}")
            return

        self.last_base_bgr = img_bgr
        self.last_slots = slots_data
        self._refresh_from_slots()

    def _refresh_from_slots(self):
        if self.last_base_bgr is None:
            return

        counts = {k: 0 for k in GIFT_KEYS}
        annotated = self.last_base_bgr.copy()
        log_lines = []

        for idx, slot in enumerate(self.last_slots, start=1):
            x, y, w, h = slot["x"], slot["y"], slot["w"], slot["h"]
            cat = slot["cat"]
            qty = slot["qty"]
            counts[cat] += qty

            log_lines.append(
                f"#{idx:02d} [{LABELS[cat]:<10}] -> {qty}x  ({slot['raw']})"
            )

            color = COLORS_BGR[cat]
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            label_text = f"#{idx} {qty}x"
            badge_w = max(58, len(label_text) * 9 + 8)
            cv2.rectangle(annotated, (x, y), (x + badge_w, y + 20), color, -1)
            cv2.putText(
                annotated,
                label_text,
                (x + 4, y + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (8, 9, 13),
                2,
            )

        for k, val in counts.items():
            self.count_vars[k].set(str(val))

        if log_lines:
            self._set_log("\n".join(log_lines))
            self.status_var.set(
                f"[{self._mode_label()}] Слотов: {len(self.last_slots)} | "
                f"Всего: {sum(counts.values())} шт. (клик по слоту = правка)"
            )
        else:
            self._set_log(
                "Подарки не найдены. Попробуйте снизить ползунок точности."
            )
            self.status_var.set("Подарки не найдены")

        self._show_preview(annotated)
        self.recalculate_totals()

    def _on_preview_click(self, event):
        if not self.last_slots or self.last_base_bgr is None:
            return
        scale, off_x, off_y = self.preview_transform
        if scale <= 0:
            return

        img_x = (event.x - off_x) / scale
        img_y = (event.y - off_y) / scale

        for idx, slot in enumerate(self.last_slots):
            if (
                slot["x"] <= img_x <= slot["x"] + slot["w"]
                and slot["y"] <= img_y <= slot["y"] + slot["h"]
            ):
                new_qty = simpledialog.askinteger(
                    "Правка количества",
                    f"Слот #{idx + 1} ({LABELS[slot['cat']]}):\n"
                    f"Введите правильное количество (0 = удалить слот):",
                    initialvalue=slot["qty"],
                    minvalue=0,
                    maxvalue=99999,
                    parent=self.root,
                )
                if new_qty is not None:
                    if new_qty == 0:
                        self.last_slots.pop(idx)
                    else:
                        slot["qty"] = int(new_qty)
                        slot["raw"] = "ручная правка"
                    self._refresh_from_slots()
                break

    def _show_preview(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        orig_w, orig_h = pil_img.size

        lbl_w = max(self.preview_label.winfo_width(), 700)
        lbl_h = max(self.preview_label.winfo_height(), 460)
        max_w = max(lbl_w - 20, 680)
        max_h = max(lbl_h - 20, 440)

        scale = min(max_w / float(orig_w), max_h / float(orig_h), 1.0)
        disp_w = max(1, int(round(orig_w * scale)))
        disp_h = max(1, int(round(orig_h * scale)))
        if scale < 1.0:
            pil_img = pil_img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)

        off_x = (lbl_w - disp_w) / 2.0
        off_y = (lbl_h - disp_h) / 2.0
        self.preview_transform = (scale, off_x, off_y)

        self.preview_photo = ImageTk.PhotoImage(pil_img)
        self.preview_label.configure(image=self.preview_photo, text="")

    def _parse_float(self, val: str) -> float:
        try:
            return float(val.replace(" ", "").replace(",", "."))
        except ValueError:
            return 0.0

    def recalculate_totals(self):
        total = 0.0
        for k in GIFT_KEYS:
            price = self._parse_float(self.price_vars[k].get())
            count = self._parse_float(self.count_vars[k].get())
            sub = price * count
            total += sub
            self.subtotal_vars[k].set(self._fmt_num(sub))
        self.total_var.set(self._fmt_num(total))

    def _fmt_num(self, value: float) -> str:
        if value.is_integer():
            return f"{int(value):,}".replace(",", " ")
        return f"{value:,.2f}".replace(",", " ")


if __name__ == "__main__":
    root = tk.Tk()
    app = GiftCalculatorApp(root)
    root.mainloop()
