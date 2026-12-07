import queue
import threading
import time
import tkinter as tk
import random
import os
import ctypes
from ctypes import wintypes
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from pathlib import Path
import json
from tkinter import font as tkfont, ttk, messagebox, simpledialog
import keyboard
import sys
import uuid
import urllib.error
import urllib.request

import mss
import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageTk
from rapidocr_onnxruntime import RapidOCR


def resource_path(relative_path):
    if hasattr(sys, "_MEIPASS"):
        base_path = Path(sys._MEIPASS)
    else:
        base_path = Path(__file__).resolve().parent

    return base_path / relative_path

class GeometricMosaic(tk.Canvas):
    def __init__(
        self,
        master,
        palette_provider,
        detailed=False,
        background_image=None,
        **kwargs,
    ):
        self.palette_provider = palette_provider
        self.detailed = detailed
        self.background_image = background_image
        self._background_photo = None
        self._background_photo_size = None
        super().__init__(master, highlightthickness=0, borderwidth=0, **kwargs)
        self.bind("<Configure>", self.redraw)

    def redraw(self, event=None):
        palette = self.palette_provider()
        self.configure(background=palette["window"])
        width = max(1, self.winfo_width())
        height = max(1, self.winfo_height())
        self.delete("mosaic")

        if palette.get("style") == "classic":
            self.configure(background=palette["window"])
            step_x = 48
            step_y = 48
            for x in range(0, width + step_x, step_x):
                self.create_line(
                    x,
                    0,
                    x,
                    height,
                    fill=palette["grid"],
                    width=1,
                    tags="mosaic",
                )
            for y in range(0, height + step_y, step_y):
                self.create_line(
                    0,
                    y,
                    width,
                    y,
                    fill=palette["grid"],
                    width=1,
                    tags="mosaic",
                )
            self.tag_lower("mosaic")
            return

        if self.background_image is not None:
            if self._background_photo_size != (width, height):
                resized = ImageOps.fit(
                    self.background_image,
                    (width, height),
                    method=Image.Resampling.LANCZOS,
                )
                self._background_photo = ImageTk.PhotoImage(
                    resized,
                    master=self,
                )
                self._background_photo_size = (width, height)
            self.create_image(
                0,
                0,
                anchor="nw",
                image=self._background_photo,
                tags="mosaic",
            )
            self.tag_lower("mosaic")
            return

        colors = palette["mosaic"] if self.detailed else palette["background_mosaic"]
        generator = random.Random(731 if self.detailed else 1943)
        min_width, max_width = (34, 96) if self.detailed else (54, 158)
        min_height, max_height = (28, 84) if self.detailed else (42, 132)
        xs = self.axis_positions(width, min_width, max_width, generator)
        ys = self.axis_positions(height, min_height, max_height, generator)

        nodes = {}
        for row, y in enumerate(ys):
            for column, x in enumerate(xs):
                local = random.Random(row * 4409 + column * 7919 + 173)
                x_jitter = min_width * 0.07 if 0 < column < len(xs) - 1 else 0
                y_jitter = min_height * 0.07 if 0 < row < len(ys) - 1 else 0
                nodes[row, column] = (
                    x + local.uniform(-x_jitter, x_jitter),
                    y + local.uniform(-y_jitter, y_jitter),
                )

        for row in range(len(ys) - 1):
            for column in range(len(xs) - 1):
                p00 = nodes[row, column]
                p10 = nodes[row, column + 1]
                p11 = nodes[row + 1, column + 1]
                p01 = nodes[row + 1, column]
                chooser = random.Random(row * 9176 + column * 1531 + 29)
                cell_width = xs[column + 1] - xs[column]
                cell_height = ys[row + 1] - ys[row]

                top = self.edge_midpoint(
                    p00,
                    p10,
                    random.Random(row * 113 + column * 17 + 404).uniform(
                        -0.12,
                        0.12,
                    ) * min_height,
                    vertical=True,
                )
                right = self.edge_midpoint(
                    p10,
                    p11,
                    random.Random(row * 113 + (column + 1) * 17 + 808).uniform(
                        -0.12,
                        0.12,
                    ) * min_width,
                    vertical=False,
                )
                bottom = self.edge_midpoint(
                    p01,
                    p11,
                    random.Random((row + 1) * 113 + column * 17 + 404).uniform(
                        -0.12,
                        0.12,
                    ) * min_height,
                    vertical=True,
                )
                left = self.edge_midpoint(
                    p00,
                    p01,
                    random.Random(row * 113 + column * 17 + 808).uniform(
                        -0.12,
                        0.12,
                    ) * min_width,
                    vertical=False,
                )
                center = (
                    (p00[0] + p10[0] + p11[0] + p01[0]) / 4
                    + chooser.uniform(-0.14, 0.14) * cell_width,
                    (p00[1] + p10[1] + p11[1] + p01[1]) / 4
                    + chooser.uniform(-0.14, 0.14) * cell_height,
                )
                shards = (
                    (p00, top, center, left),
                    (top, p10, right, center),
                    (center, right, p11, bottom),
                    (left, center, bottom, p01),
                )

                for shard in shards:
                    fill = chooser.choice(colors)
                    if chooser.random() < (0.012 if self.detailed else 0.018):
                        fill = palette["accent_deep"]
                    self.draw_glass_shard(shard, fill, chooser, palette)
        self.tag_lower("mosaic")

    @staticmethod
    def axis_positions(length, minimum, maximum, generator):
        positions = [0]
        while positions[-1] < length:
            step = generator.randint(minimum, maximum)
            positions.append(min(length, positions[-1] + step))
        return positions

    @staticmethod
    def edge_midpoint(first, second, offset, vertical):
        midpoint_x = (first[0] + second[0]) / 2
        midpoint_y = (first[1] + second[1]) / 2
        if vertical:
            midpoint_y += offset
        else:
            midpoint_x += offset
        return midpoint_x, midpoint_y

    def draw_glass_shard(self, points, fill, chooser, palette):
        coords = tuple(value for point in points for value in point)
        self.create_polygon(
            coords,
            fill=fill,
            outline=palette["lead"],
            width=2 if self.detailed else 3,
            joinstyle="round",
            tags="mosaic",
        )

        if chooser.random() < 0.52:
            first, second, third, fourth = points
            glint = chooser.choice(palette["glass_glints"])
            facet = (
                first,
                (
                    first[0] * 0.38 + second[0] * 0.62,
                    first[1] * 0.38 + second[1] * 0.62,
                ),
                (
                    first[0] * 0.5 + fourth[0] * 0.5,
                    first[1] * 0.5 + fourth[1] * 0.5,
                ),
            )
            self.create_polygon(
                tuple(value for point in facet for value in point),
                fill=glint,
                outline="",
                tags="mosaic",
            )

        if chooser.random() < 0.38:
            first, second = points[0], points[1]
            self.create_line(
                first[0] + 1,
                first[1] + 1,
                second[0] - 1,
                second[1] + 1,
                fill=palette["lead_glint"],
                width=1,
                tags="mosaic",
            )

class MosaicTextView(tk.Frame):
    def __init__(self, master, palette_provider, background_image=None):
        super().__init__(master, borderwidth=0, highlightthickness=0)
        self.palette_provider = palette_provider
        self._text = ""
        self._font = tkfont.Font(family="Segoe UI", size=11)
        self.canvas = GeometricMosaic(
            self,
            palette_provider,
            detailed=True,
            background_image=background_image,
            yscrollincrement=24,
            cursor="xterm",
            takefocus=True,
        )
        self.scrollbar = tk.Scrollbar(
            self,
            orient="vertical",
            command=self.canvas.yview,
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.bind("<Configure>", self.redraw_content)
        self.canvas.bind("<Control-c>", self.copy_text)
        self.canvas.bind("<MouseWheel>", self.on_mousewheel)

    def set_text(self, text):
        self._text = text
        self.redraw_content()

    def delete(self, start, end=None):
        self._text = ""
        self.redraw_content()

    def insert(self, index, text):
        self._text = f"{self._text}{text}" if index == "end" else str(text)
        self.redraw_content()

    def copy_text(self, event=None):
        self.clipboard_clear()
        self.clipboard_append(self._text)
        return "break"

    def on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120), "units")
        return "break"

    def set_palette(self):
        palette = self.palette_provider()
        self.configure(background=palette["panel"])
        self.canvas.configure(background=palette["panel"])
        self.canvas.redraw()
        self.redraw_content()

    def redraw_content(self, event=None):
        if not hasattr(self, "canvas"):
            return
        palette = self.palette_provider()
        super().configure(background=palette["panel"])
        self.canvas.configure(background=palette["panel"])
        self.canvas.delete("content")
        width = max(1, self.canvas.winfo_width() - 34)
        margin_x = 18
        margin_y = 16
        line_height = self._font.metrics("linespace") + 6
        lines = []
        for paragraph in self._text.splitlines() or [""]:
            words = paragraph.split()
            if not words:
                lines.append("")
                continue
            current = ""
            for word in words:
                candidate = f"{current} {word}".strip()
                if current and self._font.measure(candidate) > width:
                    lines.append(current)
                    current = word
                else:
                    current = candidate
            lines.append(current)

        content_height = max(
            self.canvas.winfo_height(),
            margin_y * 2 + max(1, len(lines)) * line_height,
        )
        self.canvas.configure(
            scrollregion=(0, 0, self.canvas.winfo_width(), content_height)
        )
        self.canvas.redraw()
        for line_number, line in enumerate(lines):
            self.canvas.create_text(
                margin_x,
                margin_y + line_number * line_height,
                text=line,
                anchor="nw",
                fill=palette["text"],
                font=self._font,
                tags="content",
            )


class GeometricButton(tk.Frame):
    def __init__(
        self,
        master,
        text="",
        command=None,
        width=16,
        state="normal",
        palette_provider=None,
        font=None,
        texture=None,
        text_color=None,
        **kwargs,
    ):
        self.palette_provider = palette_provider
        self.text = text
        self.command = command
        self.state = state
        self.char_width = width
        self.button_font = font or ("Segoe UI", 9, "bold")
        self.texture = texture
        self.text_color = text_color
        self.hovered = False
        super().__init__(master, borderwidth=0, highlightthickness=0)
        self.canvas = tk.Canvas(
            self,
            width=max(44, width * 8),
            height=38,
            borderwidth=0,
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)
        self.bind("<Configure>", self.redraw)
        self.canvas.bind("<Configure>", self.redraw)
        for target in (self, self.canvas):
            target.bind("<Enter>", self.on_enter)
            target.bind("<Leave>", self.on_leave)
            target.bind("<Button-1>", self.on_click)
        self.redraw()

    def config(self, **kwargs):
        if "text" in kwargs:
            self.text = kwargs.pop("text")
        if "command" in kwargs:
            self.command = kwargs.pop("command")
        if "state" in kwargs:
            self.state = kwargs.pop("state")
        if "width" in kwargs:
            self.char_width = kwargs.pop("width")
            self.canvas.config(width=max(44, self.char_width * 8))
        if "font" in kwargs:
            self.button_font = kwargs.pop("font")
        if "text_color" in kwargs:
            self.text_color = kwargs.pop("text_color")
        self.redraw()

    configure = config

    def on_enter(self, event=None):
        self.hovered = True
        self.redraw()

    def on_leave(self, event=None):
        self.hovered = False
        self.redraw()

    def on_click(self, event=None):
        if self.state != "disabled" and self.command:
            self.command()

    def set_palette(self):
        self.redraw()

    def redraw(self, event=None):
        if not hasattr(self, "canvas"):
            return
        palette = self.palette_provider()
        super().configure(background=palette["surface"])
        self.canvas.configure(background=palette["surface"])
        width = max(self.canvas.winfo_width(), self.char_width * 8, 44)
        height = max(self.canvas.winfo_height(), 38)
        self.canvas.delete("all")
        disabled = self.state == "disabled"
        fill = (
            palette["button_disabled"]
            if disabled
            else palette["button_hover"]
            if self.hovered
            else palette["button"]
        )
        if self.texture is not None and palette.get("style") != "classic":
            points = (
                8, 2, width * 0.36, 3, width * 0.41, 1,
                width * 0.76, 3, width - 8, 2, width - 3, height * 0.25,
                width - 1, height * 0.67, width - 9, height - 2,
                width * 0.67, height - 4, width * 0.56, height - 1,
                width * 0.19, height - 3, 5, height * 0.79,
                2, height * 0.48, 5, height * 0.24,
            )
            shadow_points = tuple(
                coordinate + (2 if index % 2 else 0)
                for index, coordinate in enumerate(points)
            )
            self.canvas.create_polygon(
                shadow_points,
                fill=palette["button_shadow"],
                outline="",
            )

            overlay_color = (
                "#24201F"
                if disabled
                else "#260D0A"
            )
            overlay_strength = 0.68 if disabled else 0.58
            texture = ImageOps.fit(
                self.texture,
                (width, height),
                method=Image.Resampling.LANCZOS,
            )
            texture = Image.blend(
                texture,
                Image.new("RGB", texture.size, overlay_color),
                overlay_strength,
            ).convert("RGBA")
            mask = Image.new("L", (width, height), 0)
            mask_points = [
                (int(points[index]), int(points[index + 1]))
                for index in range(0, len(points), 2)
            ]
            ImageDraw.Draw(mask).polygon(mask_points, fill=255)
            texture.putalpha(mask)
            self._texture_photo = ImageTk.PhotoImage(texture, master=self.canvas)
            self.canvas.create_image(
                0,
                0,
                anchor="nw",
                image=self._texture_photo,
            )
            self.canvas.create_polygon(
                points,
                fill="",
                outline=palette["button_edge"],
                width=2,
                joinstyle="round",
            )
            self.canvas.create_line(
                points[0],
                points[1],
                points[2],
                points[3],
                points[4],
                points[5],
                fill=palette["button_shine"] if self.hovered else palette["lead_glint"],
                width=1,
            )
        else:
            points = (
                7, 2, width - 9, 2, width - 2, 9,
                width - 2, height - 9, width - 9, height - 2,
                9, height - 2, 2, height - 9, 2, 9,
            )
            self.canvas.create_polygon(
                tuple(
                    coordinate + (3 if index % 2 else 0)
                    for index, coordinate in enumerate(points)
                ),
                fill=palette["button_shadow"],
                outline="",
            )
            self.canvas.create_polygon(
                points,
                fill=palette["button_edge"],
                outline=palette["lead_glint"],
                width=1,
            )
            self.canvas.create_polygon(
                6, 5, width - 10, 5, width - 5, 10,
                width - 5, height - 10, width - 10, height - 5,
                10, height - 5, 5, height - 10, 5, 10,
                fill=fill,
                outline=palette["button_edge"],
                width=1,
            )
            self.canvas.create_polygon(
                8, 7, width * 0.38, 7, width * 0.31, height * 0.44,
                7, height * 0.54,
                fill=palette["button_facet"] if not disabled else fill,
                outline="",
            )
            self.canvas.create_polygon(
                width * 0.72, height * 0.52,
                width - 6, height * 0.43,
                width - 6, height - 10,
                width - 12, height - 6,
                fill=palette["button_dark_facet"] if not disabled else fill,
                outline="",
            )
            self.canvas.create_line(
                10,
                7,
                width * 0.34,
                7,
                fill=palette["button_shine"],
                width=1,
            )
        for offset_x, offset_y in (
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
        ):
            self.canvas.create_text(
                width / 2 + offset_x,
                height / 2 + offset_y,
                text=self.text,
                fill=palette["button_edge"],
                font=self.button_font,
                width=max(30, width - 24),
                justify="center",
            )
        self.canvas.create_text(
            width / 2,
            height / 2,
            text=self.text,
            fill=(
                "#D7C8BE"
                if disabled
                else self.text_color or palette["button_text"]
            ),
            font=self.button_font,
            width=max(30, width - 24),
            justify="center",
        )


TRANSLATION_ENGINES = {
    "ollama": "AI lokalny",
    "argos": "Argos offline",
    "online": "Online",
}

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_DEFAULT_MODEL = "translategemma"

TRANSLATEGEMMA_PROMPT = (
    "You are a professional English (en) to Polish (pl) translator. "
    "Your goal is to accurately convey the meaning and nuances of the "
    "original English text while adhering to Polish grammar, vocabulary, "
    "and cultural sensitivities.\n"
    "Produce only the Polish translation, without any additional "
    "explanations or commentary. Please translate the following English "
    "text into Polish:\n\n\n"
)


class TranslationService:
    """Tlumaczenie EN -> PL: lokalnie (Ollama/Argos) lub online."""

    def __init__(self, executor):
        self.executor = executor
        self.engine = "ollama"
        self.online_fallback = True
        self.ollama_model = OLLAMA_DEFAULT_MODEL
        self.ollama_url = OLLAMA_URL
        self._argos_ready = False
        self._argos_lock = threading.Lock()

    # ---------- Ollama (TranslateGemma lub inny model) ----------
    def _ollama_request(self, path, payload, timeout):
        request = urllib.request.Request(
            self.ollama_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            if exc.code == 404 or "not found" in body.lower():
                raise RuntimeError(
                    f"Brak modelu '{self.ollama_model}' w Ollama. "
                    f"Uruchom w terminalu: ollama pull {self.ollama_model}"
                ) from exc
            raise RuntimeError(f"Ollama zwrocila blad {exc.code}: {body[:200]}") from exc
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            raise RuntimeError(
                f"Nie mozna polaczyc sie z Ollama ({self.ollama_url}). "
                "Upewnij sie, ze Ollama jest zainstalowana i uruchomiona."
            ) from exc

    def _translate_ollama(self, text):
        data = self._ollama_request(
            "/api/chat",
            {
                "model": self.ollama_model,
                "messages": [
                    {"role": "user", "content": TRANSLATEGEMMA_PROMPT + text}
                ],
                "stream": False,
                "keep_alive": "30m",
                "options": {"temperature": 0},
            },
            timeout=180,
        )
        return str(data.get("message", {}).get("content", "")).strip()

    # ---------- Argos Translate (offline, CPU) ----------
    def _ensure_argos(self):
        if self._argos_ready:
            return
        try:
            import argostranslate.package
            import argostranslate.translate
        except ImportError as exc:
            raise RuntimeError(
                "Brak biblioteki Argos. Zainstaluj: pip install argostranslate"
            ) from exc
        languages = argostranslate.translate.get_installed_languages()
        english = next((l for l in languages if l.code == "en"), None)
        polish = next((l for l in languages if l.code == "pl"), None)
        if not (english and polish and english.get_translation(polish)):
            # Jednorazowe pobranie modelu EN->PL (potem dziala bez internetu).
            argostranslate.package.update_package_index()
            package = next(
                (
                    p
                    for p in argostranslate.package.get_available_packages()
                    if p.from_code == "en" and p.to_code == "pl"
                ),
                None,
            )
            if package is None:
                raise RuntimeError("Nie znaleziono pakietu Argos EN->PL")
            argostranslate.package.install_from_path(package.download())
        self._argos_ready = True

    def _translate_argos(self, text):
        import argostranslate.translate

        with self._argos_lock:
            self._ensure_argos()
            translated = argostranslate.translate.translate(text, "en", "pl")
        return translated.strip()

    # ---------- Online (stary sposob, z limitami) ----------
    def _translate_online(self, text):
        try:
            from deep_translator import GoogleTranslator, MyMemoryTranslator
        except ImportError as exc:
            raise RuntimeError(
                "Brak biblioteki deep-translator (pip install deep-translator)"
            ) from exc
        google_future = self.executor.submit(
            lambda: GoogleTranslator(source="en", target="pl").translate(text)
        )
        fallback_future = self.executor.submit(
            lambda: MyMemoryTranslator(
                source="english",
                target="polish",
            ).translate(text)
        )
        errors = []
        for future in as_completed((google_future, fallback_future), timeout=15):
            try:
                result = future.result()
                if result:
                    google_future.cancel()
                    fallback_future.cancel()
                    return result
            except Exception as exc:
                errors.append(str(exc))
        raise RuntimeError("; ".join(errors) or "Brak wyniku tlumaczenia online")

    # ---------- API ----------
    def _run(self, engine, text):
        if engine == "ollama":
            return self._translate_ollama(text)
        if engine == "argos":
            return self._translate_argos(text)
        return self._translate_online(text)

    def translate(self, text):
        engine = self.engine
        try:
            result = self._run(engine, text)
            if result:
                return result
            raise RuntimeError("Pusty wynik tlumaczenia")
        except Exception as primary_error:
            if engine == "online" or not self.online_fallback:
                raise
            try:
                return self._run("online", text)
            except Exception:
                raise primary_error

    def warm_up(self):
        """Laduje model z wyprzedzeniem, zeby pierwsze tlumaczenie bylo szybkie."""
        if self.engine == "ollama":
            self._ollama_request(
                "/api/generate",
                {"model": self.ollama_model, "prompt": "", "keep_alive": "30m"},
                timeout=180,
            )
        elif self.engine == "argos":
            with self._argos_lock:
                self._ensure_argos()


class ScreenTranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.withdraw()
        self.root.title("translator OCR")
        self.root.geometry("760x520")
        self.root.minsize(420, 360)

        local_app_data = os.environ.get("LOCALAPPDATA")
        self.data_directory = (
            Path(local_app_data) / "TlumaczEkranu"
            if local_app_data
            else Path.home() / ".tlumacz_ekranu"
        )
        self.screenshots_directory = self.data_directory / "screenshots"
        self.settings_path = self.data_directory / "settings.json"
        self._geometry_save_id = None
        self._poll_messages_id = None
        self._startup_warnings = []
        self._last_persistence_error = None

        artwork_directory = resource_path("grafiki")

        icon_path = str(artwork_directory / "Oko mozaika.ico")
        self.root.iconbitmap(icon_path)
        self.root.iconbitmap(default=icon_path)

        self.text_background_image = Image.open(
            artwork_directory / "text_background.jpg"
        ).convert("RGB")

        self.window_background_image = Image.open(
            artwork_directory / "window_background.jpg"
        ).convert("RGB")

        self.button_texture_image = Image.open(
            artwork_directory / "button_texture.jpg"
        ).convert("RGB")

        text_tint = Image.new(
            "RGB",
            self.text_background_image.size,
            "#031329",
        )

        self.text_background_image = Image.blend(
            self.text_background_image,
            text_tint,
            0.56,
        )

        self.running = threading.Event()
        self.worker = None
        self.messages = queue.Queue()
        self.translator = None
        self.ocr = None
        self.fallback_translator = None
        self.capture_region = None
        self.refresh_rate = 3.0
        self.window_geometry = "760x520+100+100"
        self.original_visible = False
        self.always_on_top = True
        self.style_mode = "classic"
        self.app_hidden_by_hotkey = False
        self.topmost_before_hotkey_hide = True
        self.source_mode = "current"
        self.selected_screenshot = None
        self.screenshots = []
        self.history_window = None
        self.ocr_ready = threading.Event()
        self.capture_lock = threading.Lock()
        self.capture_excluded_windows = set()
        self.settings_window = None
        self.ocr_hotkey = None
        self.screenshot_hotkey = None
        self.visibility_hotkey = None
        self.ocr_hotkey_handle = None
        self.screenshot_hotkey_handle = None
        self.assigning_hotkey = None
        self.init_thread = None
        self.ocr_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="screen-ocr",
        )
        self.translation_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="screen-translation",
        )
        self.translation_service = TranslationService(self.translation_executor)
        self.load_persistent_state()
        try:
            self.root.geometry(self.window_geometry)
        except tk.TclError as exc:
            self._startup_warnings.append(
                f"Nie mozna przywrocic pozycji okna: {exc}"
            )

        self.backdrop = GeometricMosaic(
            root,
            self.get_palette,
            detailed=False,
            background_image=self.window_background_image,
        )
        self.backdrop.place(x=0, y=0, relwidth=1, relheight=1)

        controls = tk.Frame(root, borderwidth=0, highlightthickness=0)
        controls.pack(fill="x", padx=10, pady=(10, 6))
        self.controls = controls
        self.controls_mosaic = GeometricMosaic(
            controls,
            self.get_palette,
            detailed=False,
            background_image=self.window_background_image,
        )
        self.controls_mosaic.place(x=0, y=0, relwidth=1, relheight=1)

        self.start_button = GeometricButton(
            controls,
            text="Rozpocznij",
            command=self.start,
            width=16,
            palette_provider=self.get_palette,
            texture=self.button_texture_image,
        )
        self.start_button.grid(row=0, column=0, padx=(0, 8), pady=(0, 6))

        self.stop_button = GeometricButton(
            controls,
            text="Zatrzymaj",
            command=self.stop,
            width=16,
            state="disabled",
            palette_provider=self.get_palette,
            texture=self.button_texture_image,
        )
        self.stop_button.grid(row=0, column=1, padx=(0, 8), pady=(0, 6))

        self.refresh_entry = None

        self.settings_button = GeometricButton(
            controls,
            text="⚙",
            command=self.open_settings,
            width=4,
            font=("Segoe UI", 14),
            palette_provider=self.get_palette,
            texture=self.button_texture_image,
        )
        self.settings_button.grid(row=0, column=3, pady=(0, 6))

        self.version_label = tk.Label(
            controls,
            text="wersja : 1.0.0.0\nstworzone przez: ussek2",
            anchor="e",
            justify="right",
            font=("Segoe UI", 8),
        )
        self.version_label.grid(
            row=0,
            column=4,
            sticky="e",
            padx=(8, 2),
            pady=(0, 6),
        )
        controls.grid_columnconfigure(4, weight=1)

        self.status = tk.Label(
            controls,
            text="Gotowe",
            anchor="e",
            fg="#555555",
        )
        self.status.grid(row=3, column=0, columnspan=5, sticky="ew", pady=(6, 0))

        self.source_button = GeometricButton(
            controls,
            text="Aktualny ekran",
            command=self.open_source_menu,
            width=20,
            palette_provider=self.get_palette,
            texture=self.button_texture_image,
        )
        self.source_button.grid(
            row=2,
            column=0,
            columnspan=5,
            sticky="w",
            pady=(6, 0),
        )

        self.text_panels = tk.PanedWindow(
            root,
            orient=tk.HORIZONTAL,
            sashrelief="flat",
            sashwidth=6,
            borderwidth=0,
        )
        self.text_panels.pack(fill="both", expand=True, padx=12, pady=(4, 10))

        original_frame = tk.Frame(self.text_panels)
        translated_frame = tk.Frame(self.text_panels)

        original_heading = tk.Label(
            original_frame,
            text="Oryginalny tekst po angielsku:",
            anchor="w",
            font=("Segoe UI", 11, "bold"),
        )
        original_heading.pack(fill="x", padx=(0, 4), pady=(0, 6))

        self.original_output = MosaicTextView(
            original_frame,
            self.get_palette,
            background_image=self.text_background_image,
        )
        self.original_output.pack(fill="both", expand=True)

        translated_heading = tk.Label(
            translated_frame,
            text="Tekst przetlumaczony na polski:",
            anchor="w",
            font=("Segoe UI", 11, "bold"),
        )
        translated_heading.pack(fill="x", padx=(4, 0), pady=(0, 6))

        self.output = MosaicTextView(
            translated_frame,
            self.get_palette,
            background_image=self.text_background_image,
        )
        self.output.pack(fill="both", expand=True)

        self.original_frame = original_frame
        self.translated_frame = translated_frame
        self.text_panels.add(original_frame)
        self.text_panels.add(translated_frame)
        self.text_panels.paneconfig(original_frame, minsize=160)
        self.text_panels.paneconfig(translated_frame, minsize=160)
        self.text_panels.forget(original_frame)
        if self.original_visible:
            self.text_panels.add(
                original_frame,
                before=translated_frame,
            )

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Configure>", self.on_root_configure)
        self.apply_theme()
        self.register_saved_hotkeys()
        self.poll_messages()
        self.initialize_engine()
        self.root.after_idle(self.show_main_window)

    def load_persistent_state(self):
        if not self.settings_path.exists():
            return
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Ustawienia musza byc obiektem JSON")
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            self._startup_warnings.append(
                f"Nie mozna odczytac ustawien: {exc}"
            )
            return

        try:
            refresh_rate = float(data.get("refresh_rate", self.refresh_rate))
            if 1 <= refresh_rate <= 60:
                self.refresh_rate = refresh_rate
            else:
                raise ValueError("Refresh rate poza zakresem 1-60 s")
        except (TypeError, ValueError):
            self._startup_warnings.append(
                "Nieprawidlowy refresh rate; pozostawiono wartosc domyslna"
            )

        geometry = data.get("window_geometry")
        if isinstance(geometry, str):
            try:
                self.root.geometry(geometry)
                self.window_geometry = geometry
            except tk.TclError:
                self._startup_warnings.append(
                    "Nieprawidlowy zapis pozycji lub rozmiaru okna"
                )

        self.always_on_top = bool(data.get("always_on_top", self.always_on_top))
        self.topmost_before_hotkey_hide = self.always_on_top
        self.original_visible = bool(
            data.get("original_visible", self.original_visible)
        )
        engine = data.get("translation_engine")
        if engine in TRANSLATION_ENGINES:
            self.translation_service.engine = engine
        self.translation_service.online_fallback = bool(
            data.get("online_fallback", self.translation_service.online_fallback)
        )
        ollama_model = data.get("ollama_model")
        if isinstance(ollama_model, str) and ollama_model.strip():
            self.translation_service.ollama_model = ollama_model.strip()
        ollama_url = data.get("ollama_url")
        if isinstance(ollama_url, str) and ollama_url.startswith("http"):
            self.translation_service.ollama_url = ollama_url.rstrip("/")

        style_mode = data.get("style_mode")
        if style_mode in ("classic", "mosaic"):
            self.style_mode = style_mode

        capture_region = data.get("capture_region")
        if isinstance(capture_region, dict):
            try:
                region = {
                    key: int(capture_region[key])
                    for key in ("left", "top", "width", "height")
                }
                if region["width"] > 0 and region["height"] > 0:
                    self.capture_region = region
            except (KeyError, TypeError, ValueError):
                self._startup_warnings.append(
                    "Nieprawidlowy zapis obszaru przechwytywania"
                )

        hotkeys = data.get("hotkeys", {})
        if isinstance(hotkeys, dict):
            for action in ("ocr", "screenshot", "visibility"):
                hotkey = hotkeys.get(action)
                if hotkey is None or (
                    isinstance(hotkey, str) and len(hotkey) <= 100
                ):
                    setattr(self, f"{action}_hotkey", hotkey)
                else:
                    self._startup_warnings.append(
                        f"Pominieto nieprawidlowy skrot: {action}"
                    )

        records = data.get("screenshots", [])
        if not isinstance(records, list):
            self._startup_warnings.append(
                "Nieprawidlowa lista screenshotow w zapisanych danych"
            )
            return

        for index, record in enumerate(records):
            try:
                screenshot_id = uuid.UUID(str(record["id"])).hex
                image_path = self.screenshots_directory / f"{screenshot_id}.png"
                with Image.open(image_path) as stored_image:
                    image = stored_image.convert("RGB")
                name = str(record["name"])
                if not name.strip():
                    raise ValueError("Nazwa screenshotu nie moze byc pusta")
                renamed = bool(record.get("renamed", False))
                if not renamed and " - " not in name:
                    renamed = True
                created_at = float(record.get("created_at", index))
                self.screenshots.append(
                    {
                        "id": screenshot_id,
                        "name": name,
                        "image": image,
                        "original": str(record.get("original", "")),
                        "translated": str(record.get("translated", "")),
                        "ready": bool(record.get("ready", False)),
                        "created_at": created_at,
                        "favorite": bool(record.get("favorite", False)),
                        "renamed": renamed,
                    }
                )
            except (KeyError, TypeError, ValueError, OSError) as exc:
                self._startup_warnings.append(
                    f"Pominieto zapis screenshotu: {exc}"
                )

        self.renumber_screenshots()

    def save_persistent_state(self):
        temporary_path = self.settings_path.with_suffix(".json.tmp")
        try:
            if self.root.state() == "normal":
                self.root.update_idletasks()
                self.window_geometry = self.root.geometry()
            self.data_directory.mkdir(parents=True, exist_ok=True)
            self.screenshots_directory.mkdir(parents=True, exist_ok=True)
            data = {
                "version": 1,
                "refresh_rate": self.refresh_rate,
                "always_on_top": self.always_on_top,
                "style_mode": self.style_mode,
                "translation_engine": self.translation_service.engine,
                "online_fallback": self.translation_service.online_fallback,
                "ollama_model": self.translation_service.ollama_model,
                "ollama_url": self.translation_service.ollama_url,
                "original_visible": self.original_visible,
                "window_geometry": self.window_geometry,
                "capture_region": self.capture_region,
                "hotkeys": {
                    "ocr": self.ocr_hotkey,
                    "screenshot": self.screenshot_hotkey,
                    "visibility": self.visibility_hotkey,
                },
                "screenshots": [
                    {
                        "id": entry["id"],
                        "name": entry["name"],
                        "original": entry["original"],
                        "translated": entry["translated"],
                        "ready": entry["ready"],
                        "created_at": entry["created_at"],
                        "favorite": entry["favorite"],
                        "renamed": entry["renamed"],
                    }
                    for entry in self.screenshots
                ],
            }
            temporary_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temporary_path, self.settings_path)
            self._last_persistence_error = None
            return True
        except (OSError, TypeError, ValueError) as exc:
            error_message = str(exc)
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                error_message = (
                    f"{error_message}; nie mozna usunac pliku tymczasowego: "
                    f"{cleanup_error}"
                )
            self._last_persistence_error = error_message
            if hasattr(self, "status") and self.status.winfo_exists():
                self.status.config(
                    text=f"Blad zapisu ustawien: {error_message}"
                )
            else:
                self._startup_warnings.append(
                    f"Blad zapisu ustawien: {error_message}"
                )
            return False

    def register_saved_hotkeys(self):
        for action in ("ocr", "screenshot", "visibility"):
            hotkey = getattr(self, f"{action}_hotkey")
            if not hotkey:
                continue
            try:
                self.register_hotkey(action, hotkey)
            except Exception as exc:
                self._startup_warnings.append(
                    f"Nie mozna przywrocic skrotu {hotkey}: {exc}"
                )

    def on_root_configure(self, event):
        if event.widget is not self.root or self.root.state() != "normal":
            return
        self.window_geometry = self.root.geometry()
        if self._geometry_save_id is not None:
            self.root.after_cancel(self._geometry_save_id)
        self._geometry_save_id = self.root.after(
            500,
            self.save_geometry_state,
        )

    def save_geometry_state(self):
        self._geometry_save_id = None
        self.save_persistent_state()

    def exclude_window_from_capture(self, window):
        if os.name != "nt":
            return False
        try:
            hwnd = wintypes.HWND(window.winfo_id())
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            set_affinity = user32.SetWindowDisplayAffinity
            set_affinity.argtypes = (wintypes.HWND, wintypes.DWORD)
            set_affinity.restype = wintypes.BOOL
            if not set_affinity(hwnd, 0x00000011):
                return False
            self.capture_excluded_windows.add(hwnd.value)
            return True
        except (AttributeError, OSError, tk.TclError):
            return False

    def show_main_window(self):
        self.root.attributes("-topmost", self.always_on_top)
        self.root.deiconify()
        if self.always_on_top:
            self.root.lift()
        self.root.update_idletasks()
        self.exclude_window_from_capture(self.root)
        if self._startup_warnings:
            warnings = "\n".join(self._startup_warnings)
            self._startup_warnings.clear()
            self.root.after(
                300,
                lambda text=warnings: messagebox.showwarning(
                    "Przywracanie danych",
                    text,
                    parent=self.root,
                ),
            )

    def initialize_engine(self):
        if self.init_thread and self.init_thread.is_alive():
            return

        self.messages.put(("status", "Ladowanie OCR..."))
        self.start_button.config(state="disabled")
        self.init_thread = threading.Thread(target=self.load_engine, daemon=True)
        self.init_thread.start()

    def load_engine(self):
        try:
            if self.ocr is None:
                self.ocr = RapidOCR()
            self.ocr_ready.set()
            for entry in self.screenshots:
                if not entry["ready"]:
                    threading.Thread(
                        target=self.process_screenshot,
                        args=(entry,),
                        daemon=True,
                    ).start()
            self.messages.put(("status", "OCR gotowy"))
        except Exception as exc:
            self.messages.put(("error", f"Nie udalo sie uruchomic OCR:\n{exc}"))
            return
        self.start_translator_warm_up()

    def start_translator_warm_up(self):
        def warm_up():
            engine = self.translation_service.engine
            if engine == "online":
                return
            self.messages.put(("status", "Ladowanie modelu tlumaczenia..."))
            try:
                self.translation_service.warm_up()
                self.messages.put(("status", "Tlumacz gotowy (lokalny)"))
            except Exception as exc:
                self.messages.put(("status", f"Tlumacz: {exc}"[:200]))

        threading.Thread(target=warm_up, daemon=True).start()

    def refresh_settings_labels(self):
        if not (self.settings_window and self.settings_window.winfo_exists()):
            return
        if hasattr(self, "ocr_hotkey_label") and self.ocr_hotkey_label.winfo_exists():
            self.ocr_hotkey_label.config(
                text=self.ocr_hotkey or "Nie przypisano"
            )
        if hasattr(self, "screenshot_hotkey_label") and self.screenshot_hotkey_label.winfo_exists():
            self.screenshot_hotkey_label.config(
                text=self.screenshot_hotkey or "Nie przypisano"
            )
        if hasattr(self, "visibility_hotkey_label") and self.visibility_hotkey_label.winfo_exists():
            self.visibility_hotkey_label.config(
                text=self.visibility_hotkey or "Nie przypisano"
            )

    def open_settings(self):
        if self.settings_window and self.settings_window.winfo_exists():
            self.settings_window.destroy()
            self.settings_window = None
            return

        window = tk.Toplevel(self.root)
        self.settings_window = window
        window.title("Ustawienia")
        window.transient(self.root)
        window.resizable(False, False)
        window.attributes("-topmost", True)

        palette = self.get_palette()
        bg = palette["surface"]
        fg = palette["text"]
        field_bg = palette["input"]
        window.configure(background=bg)

        frame = tk.Frame(window, background=bg)
        frame.pack(fill="both", expand=True, padx=12, pady=12)

        def add_button(row, text, command, width=24):
            button = GeometricButton(
                frame,
                text=text,
                command=command,
                width=width,
                palette_provider=self.get_palette,
                texture=self.button_texture_image,
            )
            button.grid(row=row, column=0, columnspan=2, sticky="ew", pady=3)
            return button

        add_button(0, "Wyznacz obszar ekranu", self.choose_capture_region)
        add_button(1, "Zrob screenshot", self.take_screenshot)

        tk.Label(
            frame,
            text="Czas OCR (s):",
            background=bg,
            foreground=fg,
        ).grid(row=2, column=0, sticky="w", pady=3)

        self.refresh_entry = tk.Entry(
            frame,
            width=8,
            justify="center",
            background=field_bg,
            foreground=fg,
            insertbackground=fg,
            relief="flat",
            highlightthickness=1,
            highlightbackground=palette["border"],
            highlightcolor=palette["accent"],
        )
        self.refresh_entry.insert(0, str(int(self.refresh_rate) if self.refresh_rate.is_integer() else self.refresh_rate))
        self.refresh_entry.grid(row=2, column=1, sticky="ew", pady=3)

        add_button(
            3,
            "Ukryj angielski" if self.original_visible else "Pokaz angielski",
            self.toggle_original_text,
        )
        self.settings_topmost_button = add_button(
            4,
            f"Always on top: {'ON' if self.always_on_top else 'OFF'}",
            self.toggle_always_on_top,
        )
        self.style_settings_button = add_button(
            5,
            f"Styl: {'Ciemny klasyczny' if self.style_mode == 'classic' else 'Mozaika'}",
            self.toggle_ui_style,
        )

        ttk.Separator(frame, orient="horizontal").grid(
            row=6,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=8,
        )

        tk.Label(
            frame,
            text="Skrót wlaczania/wylaczania OCR:",
            background=bg,
            foreground=fg,
        ).grid(row=7, column=0, columnspan=2, sticky="w")

        self.ocr_hotkey_label = tk.Label(
            frame,
            text=self.ocr_hotkey or "Nie przypisano",
            background=palette["input"],
            foreground=fg,
            width=24,
            padx=8,
            pady=6,
            font=("Segoe UI", 9, "bold"),
        )
        self.ocr_hotkey_label.grid(row=8, column=0, columnspan=2, sticky="ew", pady=3)

        add_button(9, "Ustaw skrot OCR", lambda: self.start_hotkey_assignment("ocr"))
        add_button(10, "Usun skrot OCR", lambda: self.remove_hotkey("ocr"))

        tk.Label(
            frame,
            text="Skrót screenshotu:",
            background=bg,
            foreground=fg,
        ).grid(row=11, column=0, columnspan=2, sticky="w")

        self.screenshot_hotkey_label = tk.Label(
            frame,
            text=self.screenshot_hotkey or "Nie przypisano",
            background=palette["input"],
            foreground=fg,
            width=24,
            padx=8,
            pady=6,
            font=("Segoe UI", 9, "bold"),
        )
        self.screenshot_hotkey_label.grid(row=12, column=0, columnspan=2, sticky="ew", pady=3)

        add_button(13, "Ustaw skrot screenshotu", lambda: self.start_hotkey_assignment("screenshot"))
        add_button(14, "Usun skrot screenshotu", lambda: self.remove_hotkey("screenshot"))

        tk.Label(
            frame,
            text="Skrot minimalizowania/przywracania:",
            background=bg,
            foreground=fg,
        ).grid(row=15, column=0, columnspan=2, sticky="w")

        self.visibility_hotkey_label = tk.Label(
            frame,
            text=self.visibility_hotkey or "Nie przypisano",
            background=palette["input"],
            foreground=fg,
            width=24,
            padx=8,
            pady=6,
            font=("Segoe UI", 9, "bold"),
        )
        self.visibility_hotkey_label.grid(
            row=16,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=3,
        )
        add_button(
            17,
            "Ustaw skrot okna",
            lambda: self.start_hotkey_assignment("visibility"),
        )
        add_button(
            18,
            "Usun skrot okna",
            lambda: self.remove_hotkey("visibility"),
        )
        ttk.Separator(frame, orient="horizontal").grid(
            row=19,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=8,
        )
        self.engine_settings_button = add_button(
            20,
            self.engine_button_text(),
            self.cycle_translation_engine,
        )
        self.fallback_settings_button = add_button(
            21,
            self.fallback_button_text(),
            self.toggle_online_fallback,
        )
        ttk.Separator(frame, orient="horizontal").grid(
            row=22,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=8,
        )
        add_button(23, "Zapisz", self.save_settings)

        x = self.settings_button.winfo_rootx()
        y = self.settings_button.winfo_rooty() + self.settings_button.winfo_height()
        window.geometry(f"+{x}+{y}")
        window.after_idle(
            lambda target=window: self.exclude_window_from_capture(target)
        )

    def engine_button_text(self):
        return f"Tlumacz: {TRANSLATION_ENGINES[self.translation_service.engine]}"

    def fallback_button_text(self):
        state = "ON" if self.translation_service.online_fallback else "OFF"
        return f"Zapas online: {state}"

    def cycle_translation_engine(self):
        engines = list(TRANSLATION_ENGINES)
        current = engines.index(self.translation_service.engine)
        self.translation_service.engine = engines[(current + 1) % len(engines)]
        if hasattr(self, "engine_settings_button"):
            self.engine_settings_button.config(text=self.engine_button_text())
        if self.ocr_ready.is_set():
            self.start_translator_warm_up()

    def toggle_online_fallback(self):
        self.translation_service.online_fallback = (
            not self.translation_service.online_fallback
        )
        if hasattr(self, "fallback_settings_button"):
            self.fallback_settings_button.config(text=self.fallback_button_text())

    def save_settings(self):
        if not self.read_refresh_rate():
            return

        if not self.save_persistent_state():
            return

        window = self.settings_window
        self.settings_window = None
        self.refresh_entry = None
        if window is not None and window.winfo_exists():
            window.destroy()
        self.status.config(text="Ustawienia zapisane")

    def toggle_always_on_top(self):
        self.always_on_top = not self.always_on_top
        self.root.attributes("-topmost", self.always_on_top)
        if hasattr(self, "always_on_top_button") and self.always_on_top_button:
            self.always_on_top_button.config(
                text=f"Always on top: {'ON' if self.always_on_top else 'OFF'}"
            )
        if hasattr(self, "settings_topmost_button"):
            self.settings_topmost_button.config(
                text=f"Always on top: {'ON' if self.always_on_top else 'OFF'}"
            )
        self.refresh_settings_labels()

    def toggle_ui_style(self):
        self.style_mode = "mosaic" if self.style_mode == "classic" else "classic"
        if hasattr(self, "style_settings_button") and self.style_settings_button:
            self.style_settings_button.config(
                text=(
                    "Styl: Ciemny klasyczny"
                    if self.style_mode == "classic"
                    else "Styl: Mozaika"
                )
            )
        self.apply_theme()
        self.status.config(
            text=(
                "Styl: ciemny klasyczny"
                if self.style_mode == "classic"
                else "Styl: mozaika"
            )
        )

    def capture_below_window(self, screen_capture, capture_area):
        with self.capture_lock:
            ready = threading.Event()
            windows = [self.root, self.settings_window, self.history_window]
            changed_windows = []

            def prepare_windows():
                for window in windows:
                    if window is None or not window.winfo_exists():
                        continue
                    if window is not self.root and window.state() == "withdrawn":
                        continue
                    hwnd = int(window.winfo_id())
                    if hwnd in self.capture_excluded_windows:
                        continue

                    try:
                        previous_alpha = float(window.attributes("-alpha"))
                        window.attributes("-alpha", 0.0)
                        changed_windows.append((window, previous_alpha, False))
                    except (tk.TclError, ValueError):
                        was_topmost = window.attributes("-topmost") in (
                            True,
                            1,
                            "1",
                        )
                        window.withdraw()
                        changed_windows.append((window, was_topmost, True))
                self.root.update_idletasks()
                ready.set()

            self.root.after(0, prepare_windows)
            if not ready.wait(timeout=2.0):
                raise TimeoutError("Nie udalo sie przygotowac okna do zrzutu ekranu")
            time.sleep(0.08)
            try:
                return screen_capture.grab(capture_area)
            finally:
                restored = threading.Event()

                def restore_windows():
                    for window, previous_value, was_withdrawn in changed_windows:
                        if not window.winfo_exists():
                            continue
                        if was_withdrawn:
                            window.deiconify()
                            window.attributes("-topmost", previous_value)
                        else:
                            window.attributes("-alpha", previous_value)
                    restored.set()

                self.root.after(0, restore_windows)
                restored.wait(timeout=1.0)

    def take_screenshot(self):
        if not self.ocr_ready.is_set():
            self.status.config(text="OCR jest jeszcze ladowany...")
            return
        self.status.config(text="Przechwytywanie screenshotu...")
        threading.Thread(
            target=self.capture_screenshot_image,
            daemon=True,
        ).start()

    def capture_screenshot_image(self):
        try:
            with mss.mss() as screen_capture:
                capture_area = (
                    self.capture_region
                    if self.capture_region is not None
                    else screen_capture.monitors[1]
                )
                screenshot = self.capture_below_window(
                    screen_capture,
                    capture_area,
                )
                image = Image.frombytes(
                    "RGB",
                    screenshot.size,
                    screenshot.rgb,
                ).copy()
        except Exception as exc:
            self.messages.put(("status", f"Blad przechwycenia: {exc}"))
            return

        self.messages.put(("screenshot_image", image))

    def store_screenshot(self, image):
        number = len(self.screenshots) + 1
        date = datetime.now().strftime("%d.%m.%Y")
        name = f"{number:02d} - {date}"
        screenshot_id = uuid.uuid4().hex
        image_path = self.screenshots_directory / f"{screenshot_id}.png"
        temporary_image_path = image_path.with_suffix(".png.tmp")
        try:
            self.screenshots_directory.mkdir(parents=True, exist_ok=True)
            image.save(
                temporary_image_path,
                format="PNG",
                compress_level=1,
            )
            os.replace(temporary_image_path, image_path)
        except OSError as exc:
            try:
                temporary_image_path.unlink(missing_ok=True)
            except OSError as cleanup_error:
                self.status.config(
                    text=(
                        f"Blad zapisu screenshotu: {exc}; "
                        f"nie mozna usunac pliku tymczasowego: {cleanup_error}"
                    )
                )
                return
            self.status.config(text=f"Nie mozna zapisac screenshotu: {exc}")
            return
        entry = {
            "id": screenshot_id,
            "name": name,
            "image": image,
            "original": "",
            "translated": "",
            "ready": False,
            "created_at": time.time(),
            "favorite": False,
            "renamed": False,
        }
        self.screenshots.append(entry)
        saved = self.save_persistent_state()
        if saved:
            self.status.config(text=f"Tworzenie OCR: {name}")
        threading.Thread(
            target=self.process_screenshot,
            args=(entry,),
            daemon=True,
        ).start()

    def extract_english_text(self, result):
        detected_lines = result[0] if isinstance(result, tuple) else result
        english_lines = []
        if detected_lines:
            for item in detected_lines:
                if len(item) >= 2 and item[1]:
                    text = str(item[1]).strip()
                    if text:
                        english_lines.append((item[0], text))

            english_lines.sort(
                key=lambda line: (
                    round(
                        (line[0][0][1] + line[0][2][1]) / 2 / 20
                    ) * 20,
                    line[0][0][0],
                )
            )
        return "\n".join(text for _, text in english_lines).strip()[:5000]

    def process_screenshot(self, entry):
        try:
            frame = np.asarray(entry["image"].convert("RGB"))
            height, width = frame.shape[:2]
            if width > 1280:
                scale = 1280 / width
                preview = Image.fromarray(frame).resize(
                    (1280, max(1, int(height * scale))),
                    Image.Resampling.LANCZOS,
                )
                frame = np.asarray(preview)

            ocr_future = self.ocr_executor.submit(self.ocr, frame)
            result = ocr_future.result(timeout=30)
            english_text = self.extract_english_text(result)
            entry["original"] = english_text
            if english_text:
                try:
                    entry["translated"] = self.translate_fast(english_text)
                except Exception as exc:
                    entry["translated"] = f"Nie udalo sie przetlumaczyc: {exc}"
            else:
                entry["translated"] = "Nie znaleziono tekstu na screenschocie."
            entry["ready"] = True
            self.messages.put(("screenshot_ready", entry))
            self.messages.put(("status", f"Screenshot gotowy: {entry['name']}"))
        except Exception as exc:
            entry["ready"] = True
            entry["original"] = ""
            entry["translated"] = f"Blad screenshotu: {exc}"
            self.messages.put(("screenshot_ready", entry))
            self.messages.put(("status", f"Blad screenshotu: {entry['name']}"))

    def renumber_screenshots(self):
        oldest_first = sorted(
            self.screenshots,
            key=lambda entry: entry["created_at"],
        )
        for index, entry in enumerate(oldest_first, start=1):
            if entry["renamed"]:
                continue
            existing_date = entry["name"].split(" - ", 1)[1]
            entry["name"] = f"{index:02d} - {existing_date}"
        if (
            self.selected_screenshot is not None
            and hasattr(self, "source_button")
            and self.source_button.winfo_exists()
        ):
            self.source_button.config(text=self.selected_screenshot["name"])

    def ordered_screenshots(self):
        return sorted(
            self.screenshots,
            key=lambda entry: (
                not entry["favorite"],
                -entry["created_at"],
            ),
        )

    def toggle_screenshot_favorite(self, entry):
        previous_value = entry["favorite"]
        entry["favorite"] = not previous_value
        if not self.save_persistent_state():
            entry["favorite"] = previous_value
        self.refresh_source_menu()

    def rename_screenshot(self, entry):
        new_name = simpledialog.askstring(
            "Zmien nazwe screenshotu",
            "Nowa nazwa:",
            initialvalue=entry["name"],
            parent=self.history_window or self.root,
        )
        if new_name is None:
            return
        new_name = new_name.strip()
        if not new_name:
            messagebox.showwarning(
                "Nieprawidlowa nazwa",
                "Nazwa screenshotu nie moze byc pusta.",
                parent=self.history_window or self.root,
            )
            return

        previous_name = entry["name"]
        previous_renamed = entry["renamed"]
        entry["name"] = new_name
        entry["renamed"] = True
        if not self.save_persistent_state():
            entry["name"] = previous_name
            entry["renamed"] = previous_renamed
            return
        if (
            self.selected_screenshot is not None
            and self.selected_screenshot["id"] == entry["id"]
        ):
            self.source_button.config(text=new_name)
        self.status.config(text=f"Zmieniono nazwe: {new_name}")
        self.refresh_source_menu()

    def refresh_source_menu(self):
        if self.history_window and self.history_window.winfo_exists():
            self.history_window.destroy()
        self.history_window = None
        self.open_source_menu()

    def clear_screenshots(self):
        previous_screenshots = list(self.screenshots)
        previous_selection = self.selected_screenshot
        previous_source_mode = self.source_mode
        self.screenshots.clear()
        self.selected_screenshot = None
        self.source_mode = "current"
        self.source_button.config(text="Aktualny ekran")
        if not self.save_persistent_state():
            self.screenshots = previous_screenshots
            self.selected_screenshot = previous_selection
            self.source_mode = previous_source_mode
            if previous_selection is not None:
                self.source_button.config(text=previous_selection["name"])
            return
        deletion_failed = False
        for entry in previous_screenshots:
            if not self.delete_screenshot_image(entry):
                deletion_failed = True
        if not deletion_failed:
            self.status.config(text="Wyczyszczono wszystkie screenshoty")
        if self.history_window and self.history_window.winfo_exists():
            self.history_window.destroy()
            self.history_window = None

    def delete_screenshot(self, screenshot_id):
        previous_screenshots = self.screenshots
        previous_names = [
            (entry, entry["name"]) for entry in previous_screenshots
        ]
        previous_selection = self.selected_screenshot
        previous_source_mode = self.source_mode
        self.screenshots = [
            entry for entry in self.screenshots
            if entry["id"] != screenshot_id
        ]
        deleted_screenshots = [
            entry for entry in previous_screenshots
            if entry["id"] == screenshot_id
        ]
        if (
            self.selected_screenshot is not None
            and self.selected_screenshot["id"] == screenshot_id
        ):
            self.selected_screenshot = None
            self.source_mode = "current"
            self.source_button.config(text="Aktualny ekran")
        self.renumber_screenshots()
        if not self.save_persistent_state():
            self.screenshots = previous_screenshots
            for entry, name in previous_names:
                entry["name"] = name
            self.selected_screenshot = previous_selection
            self.source_mode = previous_source_mode
            if previous_selection is not None:
                self.source_button.config(text=previous_selection["name"])
            return
        for entry in deleted_screenshots:
            self.delete_screenshot_image(entry)
        if self.history_window and self.history_window.winfo_exists():
            self.history_window.destroy()
            self.history_window = None
        self.open_source_menu()

    def delete_screenshot_image(self, entry):
        image_path = self.screenshots_directory / f"{entry['id']}.png"
        try:
            image_path.unlink(missing_ok=True)
            return True
        except OSError as exc:
            self.status.config(
                text=f"Nie mozna usunac pliku screenshotu: {exc}"
            )
            return False

    def select_screenshot(self, entry):
        self.source_mode = "screenshot"
        self.selected_screenshot = entry
        self.source_button.config(text=entry["name"])
        self.messages.put(("original", entry["original"]))
        self.messages.put(("text", entry["translated"]))
        self.status.config(
            text=(
                f"Wybrano {entry['name']}"
                if entry["ready"]
                else f"Przetwarzanie {entry['name']}..."
            )
        )
        if self.history_window and self.history_window.winfo_exists():
            self.history_window.destroy()
            self.history_window = None

    def open_source_menu(self):
        if self.history_window and self.history_window.winfo_exists():
            self.history_window.destroy()
            self.history_window = None
            return

        window = tk.Toplevel(self.root)
        self.history_window = window
        window.title("Wybierz zrodlo")
        window.transient(self.root)
        window.attributes("-topmost", True)
        window.resizable(False, False)

        palette = self.get_palette()
        bg = palette["surface"]
        fg = palette["text"]
        window.configure(background=bg)

        frame = tk.Frame(window, background=bg)
        frame.pack(fill="both", expand=True, padx=8, pady=8)
        frame.grid_columnconfigure(0, weight=1)

        current_button = GeometricButton(
            frame,
            text="Aktualny ekran",
            command=lambda: self.select_current_screen(window),
            width=28,
            palette_provider=self.get_palette,
            texture=self.button_texture_image,
        )
        current_button.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 6))

        clear_button = GeometricButton(
            frame,
            text="Wyczysc wszystkie screenshoty",
            command=self.clear_screenshots,
            width=28,
            palette_provider=self.get_palette,
            texture=self.button_texture_image,
        )
        clear_button.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(0, 6))

        for index, entry in enumerate(self.ordered_screenshots(), start=2):
            name_button = GeometricButton(
                frame,
                text=entry["name"],
                command=lambda item=entry: self.select_screenshot(item),
                width=23,
                palette_provider=self.get_palette,
                texture=self.button_texture_image,
            )
            name_button.grid(row=index, column=0, sticky="ew", padx=(0, 4), pady=2)

            favorite_button = GeometricButton(
                frame,
                text="★" if entry["favorite"] else "☆",
                command=lambda item=entry: self.toggle_screenshot_favorite(item),
                width=3,
                font=("Segoe UI Symbol", 12, "bold"),
                text_color=palette["accent"] if entry["favorite"] else palette["muted"],
                palette_provider=self.get_palette,
                texture=self.button_texture_image,
            )
            favorite_button.grid(row=index, column=1, padx=(0, 4), pady=2)

            rename_button = GeometricButton(
                frame,
                text="Zmien",
                command=lambda item=entry: self.rename_screenshot(item),
                width=6,
                palette_provider=self.get_palette,
                texture=self.button_texture_image,
            )
            rename_button.grid(row=index, column=2, padx=(0, 4), pady=2)

            delete_button = GeometricButton(
                frame,
                text="X",
                command=lambda item=entry: self.delete_screenshot(item["id"]),
                width=3,
                palette_provider=self.get_palette,
                texture=self.button_texture_image,
            )
            delete_button.grid(row=index, column=3, sticky="e", pady=2)

        x = self.source_button.winfo_rootx()
        y = self.source_button.winfo_rooty() + self.source_button.winfo_height()
        window.geometry(f"+{x}+{y}")
        window.after_idle(
            lambda target=window: self.exclude_window_from_capture(target)
        )

    def select_current_screen(self, window):
        self.source_mode = "current"
        self.selected_screenshot = None
        self.source_button.config(text="Aktualny ekran")
        self.status.config(text="Aktualny ekran")
        window.destroy()
        self.history_window = None

    def toggle_original_text(self):
        self.original_visible = not self.original_visible
        if self.original_visible:
            self.text_panels.paneconfigure(
                self.original_frame,
                minsize=160,
            )
            self.text_panels.add(
                self.original_frame,
                before=self.translated_frame,
            )
            if hasattr(self, "hide_original_button") and self.hide_original_button:
                self.hide_original_button.config(text="Ukryj angielski")
            self.text_panels.after_idle(
                lambda: self.text_panels.sash_place(
                    0,
                    max(160, self.text_panels.winfo_width() // 2),
                    0,
                )
            )
        else:
            self.text_panels.forget(self.original_frame)
            if hasattr(self, "hide_original_button") and self.hide_original_button:
                self.hide_original_button.config(text="Pokaz angielski")
        self.refresh_settings_labels()

    def start_hotkey_assignment(self, action):
        if self.assigning_hotkey:
            return
        self.assigning_hotkey = action
        label = {
            "ocr": self.ocr_hotkey_label,
            "screenshot": self.screenshot_hotkey_label,
            "visibility": self.visibility_hotkey_label,
        }[action]
        label.config(text="Nacisnij klawisz lub kombinacje...")

        def wait_for_hotkey():
            try:
                hotkey = keyboard.read_hotkey(suppress=False)
                if hotkey.lower() in ("esc", "escape"):
                    current_hotkey = getattr(self, f"{action}_hotkey")
                    self.root.after(
                        0,
                        lambda: label.config(
                            text=current_hotkey or "Nie przypisano"
                        ),
                    )
                    self.assigning_hotkey = None
                    return
                self.root.after(0, lambda: self.apply_hotkey(action, hotkey, label))
            except Exception as exc:
                self.root.after(0, lambda: self.status.config(
                    text=f"Blad skrotu: {exc}"
                ))
                self.assigning_hotkey = None

        threading.Thread(target=wait_for_hotkey, daemon=True).start()

    def apply_hotkey(self, action, hotkey, label):
        self.remove_hotkey(action)
        try:
            self.register_hotkey(action, hotkey)
            setattr(self, f"{action}_hotkey", hotkey)
            label.config(text=hotkey)
            self.assigning_hotkey = None
            self.status.config(text=f"Przypisano skrot: {hotkey}")
        except Exception as exc:
            self.assigning_hotkey = None
            label.config(text="Nie przypisano")
            self.status.config(text=f"Blad przypisania: {exc}")

    def register_hotkey(self, action, hotkey):
        if action == "ocr":
            keyboard.add_hotkey(
                hotkey,
                self.toggle_ocr_by_hotkey,
                suppress=False,
            )
        elif action == "screenshot":
            keyboard.add_hotkey(
                hotkey,
                lambda: self.root.after(0, self.take_screenshot),
                suppress=False,
            )
        elif action == "visibility":
            keyboard.add_hotkey(
                hotkey,
                self.toggle_visibility_by_hotkey,
                suppress=False,
            )
        else:
            raise ValueError(f"Nieznana akcja skrotu: {action}")

    def toggle_ocr_by_hotkey(self):
        self.root.after(0, self.toggle_ocr)

    def toggle_ocr(self):
        if self.running.is_set():
            self.stop()
        else:
            self.start()

    def toggle_visibility_by_hotkey(self):
        self.root.after(0, self.toggle_app_visibility)

    def toggle_app_visibility(self):
        if self.app_hidden_by_hotkey or self.root.state() == "iconic":
            self.root.deiconify()
            self.always_on_top = self.topmost_before_hotkey_hide
            self.root.attributes("-topmost", self.always_on_top)
            if self.always_on_top:
                self.root.lift()
            self.app_hidden_by_hotkey = False
            self.status.config(text="Przywrocono okno programu")
            return

        self.topmost_before_hotkey_hide = self.always_on_top
        self.always_on_top = False
        self.root.attributes("-topmost", False)
        self.app_hidden_by_hotkey = True
        self.root.iconify()

    def remove_hotkey(self, action):
        try:
            if action == "ocr" and self.ocr_hotkey:
                keyboard.remove_hotkey(self.ocr_hotkey)
                self.ocr_hotkey = None
                if hasattr(self, "ocr_hotkey_label"):
                    self.ocr_hotkey_label.config(text="Nie przypisano")
            elif action == "screenshot" and self.screenshot_hotkey:
                keyboard.remove_hotkey(self.screenshot_hotkey)
                self.screenshot_hotkey = None
                if hasattr(self, "screenshot_hotkey_label"):
                    self.screenshot_hotkey_label.config(text="Nie przypisano")
            elif action == "visibility" and self.visibility_hotkey:
                keyboard.remove_hotkey(self.visibility_hotkey)
                self.visibility_hotkey = None
                if hasattr(self, "visibility_hotkey_label"):
                    self.visibility_hotkey_label.config(text="Nie przypisano")
        except KeyError:
            pass
        self.assigning_hotkey = None
        self.status.config(text="Usunieto przypisanie skrotu")

    def read_refresh_rate(self):
        try:
            if not (hasattr(self, "refresh_entry") and self.refresh_entry is not None):
                value = self.refresh_rate
            elif not self.refresh_entry.winfo_exists():
                value = self.refresh_rate
            else:
                value = float(self.refresh_entry.get().replace(",", ".").strip())
            if value < 1 or value > 60:
                raise ValueError
            self.refresh_rate = value
            return True
        except (TypeError, ValueError):
            self.status.config(text="Refresh rate musi byc liczba od 1 do 60 s")
            if hasattr(self, "refresh_entry") and self.refresh_entry is not None:
                try:
                    if self.refresh_entry.winfo_exists():
                        self.refresh_entry.focus_set()
                except tk.TclError:
                    pass
            return False

    def choose_capture_region(self):
        if self.running.is_set():
            self.stop()

        self.root.withdraw()
        with mss.mss() as screen_capture:
            monitor = screen_capture.monitors[1]

        left = int(monitor["left"])
        top = int(monitor["top"])
        width = int(monitor["width"])
        height = int(monitor["height"])

        overlay = tk.Toplevel(self.root)
        overlay.title("Wyznacz obszar OCR")
        overlay.overrideredirect(True)
        overlay.attributes("-topmost", True)
        overlay.attributes("-alpha", 0.38)
        overlay.configure(cursor="crosshair", background="#111111")
        overlay.geometry(f"{width}x{height}+{left}+{top}")
        overlay.lift()

        canvas = tk.Canvas(
            overlay,
            background="#111111",
            highlightthickness=0,
            cursor="crosshair",
        )
        canvas.pack(fill="both", expand=True)

        instruction = canvas.create_text(
            width // 2,
            25,
            text="Przeciagnij myszka, aby wyznaczyc obszar OCR. Esc - anuluj.",
            fill="white",
            font=("Segoe UI", 12, "bold"),
        )
        selection_rectangle = None
        start_position = None

        def cancel(event=None):
            overlay.destroy()
            self.root.deiconify()
            self.root.lift()

        def begin_selection(event):
            nonlocal start_position, selection_rectangle
            start_position = (event.x, event.y)
            if selection_rectangle is not None:
                canvas.delete(selection_rectangle)
            selection_rectangle = canvas.create_rectangle(
                event.x,
                event.y,
                event.x,
                event.y,
                outline="#00bfff",
                width=3,
                fill="#ffffff",
                stipple="gray25",
            )

        def update_selection(event):
            if start_position is None or selection_rectangle is None:
                return
            canvas.coords(
                selection_rectangle,
                start_position[0],
                start_position[1],
                event.x,
                event.y,
            )

        def finish_selection(event):
            nonlocal start_position
            if start_position is None:
                return

            x1 = min(start_position[0], event.x)
            y1 = min(start_position[1], event.y)
            x2 = max(start_position[0], event.x)
            y2 = max(start_position[1], event.y)

            if x2 - x1 < 20 or y2 - y1 < 20:
                cancel()
                self.status.config(text="Wybor obszaru jest za maly")
                return

            self.capture_region = {
                "left": left + x1,
                "top": top + y1,
                "width": x2 - x1,
                "height": y2 - y1,
            }
            overlay.destroy()
            self.root.deiconify()
            self.root.lift()
            if hasattr(self, "region_button") and self.region_button:
                self.region_button.config(text="Obszar wybrany")
            self.status.config(
                text=f"Wybrano obszar: {x2 - x1} x {y2 - y1} px"
            )

        canvas.bind("<ButtonPress-1>", begin_selection)
        canvas.bind("<B1-Motion>", update_selection)
        canvas.bind("<ButtonRelease-1>", finish_selection)
        overlay.bind("<Escape>", cancel)
        overlay.focus_force()

    def get_palette(self):
        if getattr(self, "style_mode", "classic") == "classic":
            return {
                "style": "classic",
                "window": "#07111F",
                "surface": "#0B1830",
                "panel": "#0E1D35",
                "input": "#101F38",
                "text": "#EDF4FF",
                "muted": "#96A8C2",
                "accent": "#F39A45",
                "accent_deep": "#C56A2D",
                "border": "#263C62",
                "lead": "#030711",
                "lead_glint": "#42607F",
                "grid": "#1A2E50",
                "glass_glints": ("#14294A", "#17304F", "#1A3658"),
                "button": "#C65A32",
                "button_hover": "#E07A40",
                "button_edge": "#572517",
                "button_facet": "#D76B38",
                "button_dark_facet": "#9E4128",
                "button_shadow": "#040916",
                "button_shine": "#FFAD63",
                "button_disabled": "#39465B",
                "button_text": "#FFF9F3",
                "background_mosaic": (
                    "#07111F",
                    "#09172A",
                    "#0B1C32",
                    "#0E223C",
                    "#112746",
                    "#153050",
                ),
                "mosaic": (
                    "#0B1830",
                    "#0D1D35",
                    "#102440",
                    "#132949",
                    "#163153",
                ),
            }

        return {
            "style": "mosaic",
            "window": "#071426",
            "surface": "#0D1D33",
            "panel": "#0B1C32",
            "input": "#09182B",
            "text": "#EAF2FB",
            "muted": "#9BB0C8",
            "accent": "#F28C28",
            "accent_deep": "#A94326",
            "border": "#1D3A5A",
            "lead": "#030B16",
            "lead_glint": "#344B63",
            "glass_glints": ("#112640", "#132A46", "#152C49", "#182F4D"),
            "button": "#B84327",
            "button_hover": "#D95D2F",
            "button_edge": "#3A1B18",
            "button_facet": "#D86337",
            "button_dark_facet": "#96351F",
            "button_shadow": "#030B16",
            "button_shine": "#F18A50",
            "button_disabled": "#60433D",
            "button_text": "#FFF8F1",
            "background_mosaic": (
                "#071426",
                "#0A1D35",
                "#0E2947",
                "#153858",
                "#19486A",
                "#205A7E",
                "#2A6A89",
                "#347B96",
            ),
            "mosaic": (
                "#0A1A30",
                "#0B1C32",
                "#0C1E35",
                "#0D2038",
                "#0E223B",
                "#0F243D",
                "#102541",
            ),
        }

    def apply_theme(self):
        palette = self.get_palette()
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "TSeparator",
            background=palette["border"],
        )

        def style_tree(widget):
            if isinstance(widget, (tk.Tk, tk.Toplevel)):
                widget.configure(background=palette["window"])
            elif isinstance(widget, GeometricMosaic):
                widget.configure(background=palette["window"])
                widget.redraw()
            elif isinstance(widget, MosaicTextView):
                widget.configure(background=palette["panel"])
                widget.set_palette()
            elif isinstance(widget, GeometricButton):
                widget.configure(background=palette["surface"])
                widget.set_palette()
            elif isinstance(widget, tk.PanedWindow):
                widget.configure(
                    background=palette["window"],
                    sashrelief="flat",
                    sashwidth=6,
                )
            elif isinstance(widget, tk.Frame):
                frame_bg = (
                    palette["panel"]
                    if widget in (self.original_frame, self.translated_frame)
                    else palette["surface"]
                )
                widget.configure(background=frame_bg)
            elif isinstance(widget, tk.Label):
                parent = widget.master
                label_bg = (
                    palette["panel"]
                    if parent in (self.original_frame, self.translated_frame)
                    else palette["surface"]
                )
                is_heading = str(widget.cget("text")).startswith(
                    ("Oryginalny tekst", "Tekst przetlumaczony")
                )
                label_fg = (
                    palette["accent"]
                    if widget is self.status or is_heading
                    else palette["muted"]
                    if widget is self.version_label
                    else palette["text"]
                )
                widget.configure(
                    background=label_bg,
                    foreground=label_fg,
                    font=(
                        "Segoe UI",
                        8
                        if widget is self.version_label
                        else 10
                        if widget is self.status
                        else 11,
                        "bold"
                        if widget is self.status or is_heading
                        else "normal",
                    ),
                )
            elif isinstance(widget, tk.Entry):
                widget.configure(
                    background=palette["input"],
                    foreground=palette["text"],
                    insertbackground=palette["text"],
                    relief="flat",
                    borderwidth=0,
                    highlightthickness=1,
                    highlightbackground=palette["border"],
                    highlightcolor=palette["accent"],
                    font=("Segoe UI", 10),
                )
            elif isinstance(widget, tk.Text):
                widget.configure(
                    background=palette["panel"],
                    foreground=palette["text"],
                    insertbackground=palette["text"],
                    selectbackground=palette["accent"],
                    selectforeground="#FFFFFF",
                    relief="flat",
                    borderwidth=0,
                    padx=12,
                    pady=12,
                    font=("Segoe UI", 11),
                )
            elif isinstance(widget, tk.Scrollbar):
                widget.configure(
                    background=palette["surface"],
                    activebackground=palette["accent"],
                    troughcolor=palette["panel"],
                    highlightbackground=palette["border"],
                    borderwidth=0,
                    width=10,
                )

            for child in widget.winfo_children():
                style_tree(child)

        style_tree(self.root)

    def start(self):
        if self.running.is_set():
            return
        if not self.read_refresh_rate():
            return
        if not self.ocr_ready.is_set():
            self.status.config(text="OCR jest ladowany...")
            return

        self.running.set()
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.status.config(text="Uruchamianie...")
        self.worker = threading.Thread(target=self.translation_loop, daemon=True)
        self.worker.start()

    def stop(self):
        self.running.clear()
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.status.config(text="Zatrzymywanie...")

    def close(self):
        if (
            self.settings_window
            and self.settings_window.winfo_exists()
            and not self.read_refresh_rate()
        ):
            return
        if self._geometry_save_id is not None:
            self.root.after_cancel(self._geometry_save_id)
            self._geometry_save_id = None
        if not self.save_persistent_state():
            messagebox.showerror(
                "Blad zapisu",
                "Nie mozna zapisac ustawien ani historii screenshotow.\n"
                "Popraw problem z zapisem i zamknij program ponownie.",
                parent=self.root,
            )
            return
        if self._geometry_save_id is not None:
            self.root.after_cancel(self._geometry_save_id)
            self._geometry_save_id = None
        if self._poll_messages_id is not None:
            self.root.after_cancel(self._poll_messages_id)
            self._poll_messages_id = None
        self.running.clear()
        try:
            keyboard.unhook_all()
        except Exception:
            pass
        self.ocr_executor.shutdown(wait=False, cancel_futures=True)
        self.translation_executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def translate_text(self, text):
        return self.translation_service.translate(text)

    def translate_fast(self, text):
        return self.translation_service.translate(text)

    def poll_messages(self):
        self._poll_messages_id = None
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "text":
                    self.output.delete("1.0", "end")
                    self.output.insert("1.0", value)
                elif kind == "original":
                    self.original_output.delete("1.0", "end")
                    self.original_output.insert("1.0", value)
                elif kind == "screenshot_ready":
                    entry = value
                    if not self.save_persistent_state():
                        self.messages.put(
                            (
                                "persistence_error",
                                self._last_persistence_error
                                or "Nieznany blad zapisu",
                            )
                        )
                    if (
                        self.source_mode == "screenshot"
                        and self.selected_screenshot is entry
                    ):
                        self.original_output.delete("1.0", "end")
                        self.original_output.insert("1.0", entry["original"])
                        self.output.delete("1.0", "end")
                        self.output.insert("1.0", entry["translated"])
                elif kind == "screenshot_image":
                    self.store_screenshot(value)
                elif kind == "status":
                    self.status.config(text=value)
                    if self.ocr_ready.is_set() and not self.running.is_set():
                        self.start_button.config(state="normal")
                elif kind == "persistence_error":
                    self.status.config(text=f"Blad zapisu danych: {value}")
                elif kind == "error":
                    self.running.clear()
                    self.start_button.config(state="normal")
                    self.stop_button.config(state="disabled")
                    self.status.config(text=value[:80])
        except queue.Empty:
            pass
        self._poll_messages_id = self.root.after(100, self.poll_messages)

    def translation_loop(self):
        try:
            last_english_text = ""
            translated_cache = {}
            last_request_time = 0
            backoff_until = 0
            with mss.mss() as screen_capture:
                while self.running.is_set():
                    cycle_started = time.monotonic()
                    now = time.monotonic()
                    if now < backoff_until:
                        self.messages.put(
                            ("status", f"Limit zapytan; ponowienie za {int(backoff_until - now)} s")
                        )
                        if not self.running.wait(self.refresh_rate):
                            break
                        continue

                    if self.source_mode == "screenshot":
                        if self.selected_screenshot is not None:
                            self.messages.put(
                                (
                                    "original",
                                    self.selected_screenshot["original"],
                                )
                            )
                            self.messages.put(
                                (
                                    "text",
                                    self.selected_screenshot["translated"],
                                )
                            )
                        elapsed = time.monotonic() - cycle_started
                        remaining = max(0.0, self.refresh_rate - elapsed)
                        if remaining and not self.running.wait(remaining):
                            break
                        continue

                    capture_area = (
                        self.capture_region
                        if self.capture_region is not None
                        else screen_capture.monitors[1]
                    )
                    screenshot = self.capture_below_window(
                        screen_capture,
                        capture_area,
                    )
                    frame = np.asarray(screenshot)
                    height, width = frame.shape[:2]
                    if width > 1280:
                        scale = 1280 / width
                        preview = Image.fromarray(frame[:, :, :3], "RGB").resize(
                            (1280, max(1, int(height * scale))),
                            Image.Resampling.LANCZOS,
                        )
                        frame = np.asarray(preview)

                    self.messages.put(("status", "Analiza ekranu..."))
                    ocr_future = self.ocr_executor.submit(self.ocr, frame)
                    while self.running.is_set() and not ocr_future.done():
                        self.running.wait(0.1)

                    if not self.running.is_set():
                        break

                    try:
                        result = ocr_future.result(timeout=0.1)
                    except Exception as exc:
                        raise RuntimeError(f"Blad OCR: {exc}") from exc
                    detected_lines = result[0] if isinstance(result, tuple) else result

                    english_lines = []
                    if detected_lines:
                        for item in detected_lines:
                            if len(item) >= 2 and item[1]:
                                text = str(item[1]).strip()
                                if text:
                                    english_lines.append((item[0], text))

                        english_lines.sort(
                            key=lambda line: (
                                round(
                                    (line[0][0][1] + line[0][2][1]) / 2 / 20
                                )
                                * 20,
                                line[0][0][0],
                            )
                        )

                    english_text = "\n".join(text for _, text in english_lines).strip()
                    if len(english_text) > 5000:
                        english_text = english_text[:5000]
                    if english_text:
                        self.messages.put(("original", english_text))
                    if english_text and english_text != last_english_text:
                        self.messages.put(("status", "Rozpoznano tekst; tlumaczenie..."))
                        if english_text in translated_cache:
                            translated = translated_cache[english_text]
                        else:
                            try:
                                last_request_time = time.monotonic()
                                translated = self.translate_fast(english_text)
                                if translated:
                                    translated_cache[english_text] = translated
                                    if len(translated_cache) > 50:
                                        translated_cache.pop(next(iter(translated_cache)))
                                backoff_until = 0
                            except Exception as exc:
                                error_text = str(exc).lower()
                                if (
                                    "429" in error_text
                                    or "too many" in error_text
                                    or "request" in error_text
                                    and "limit" in error_text
                                ):
                                    backoff_until = time.monotonic() + 60
                                    self.messages.put(
                                        ("status", "Serwer ograniczyl zapytania; przerwa 60 s")
                                    )
                                    translated = None
                                    last_english_text = ""
                                else:
                                    raise

                        if translated:
                            self.messages.put(("text", translated))
                            self.messages.put(("status", "Tlumaczenie aktywne"))
                            last_english_text = english_text
                    elif not english_text:
                        last_english_text = ""
                        self.messages.put(("original", ""))
                        self.messages.put(("status", "Nie znaleziono tekstu na ekranie"))

                    elapsed = time.monotonic() - cycle_started
                    remaining = max(0.0, self.refresh_rate - elapsed)
                    if remaining and not self.running.wait(remaining):
                        break

            self.messages.put(("status", "Zatrzymano"))
        except Exception as exc:
            self.messages.put(("error", str(exc)))
            self.running.clear()
            self.messages.put(("status", "Blad"))


if __name__ == "__main__":
    root = tk.Tk()
    app = ScreenTranslatorApp(root)
    root.mainloop()