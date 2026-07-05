import os
import re
import shutil
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import pytesseract


class OCRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("OCR Photo Reader")
        self.root.geometry("980x720")
        self.root.minsize(900, 680)

        self.image_path = None
        self.current_image = None
        self.processed_image = None
        self._is_processing = False
        self._ocr_thread = None
        self._preprocessed_thresh = None
        self._preprocessed_source = None
        self._action_buttons = []

        self._configure_tesseract()
        self._build_ui()

    def _configure_tesseract(self):
        candidates = [
            "/opt/homebrew/bin/tesseract",
            "/usr/local/bin/tesseract",
            "/usr/bin/tesseract",
            "/Users/inuit/miniconda3/bin/tesseract",
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                tesseract_cmd = candidate
                break

        if not tesseract_cmd:
            tesseract_cmd = shutil.which("tesseract")

        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

        tessdata_dir = self._find_tessdata_dir(tesseract_cmd)
        if tessdata_dir:
            os.environ["TESSDATA_PREFIX"] = tessdata_dir

    def _find_tessdata_dir(self, tesseract_cmd):
        candidate_dirs = []

        if tesseract_cmd:
            tesseract_dir = os.path.dirname(tesseract_cmd)
            candidate_dirs.extend(
                [
                    os.path.join(tesseract_dir, "..", "share", "tessdata"),
                    os.path.join(tesseract_dir, "..", "..", "share", "tessdata"),
                    os.path.join(os.path.dirname(tesseract_dir), "share", "tessdata"),
                ]
            )

        candidate_dirs.extend(
            [
                "/opt/homebrew/share/tessdata",
                "/usr/local/share/tessdata",
                "/usr/share/tessdata",
                "/Users/inuit/miniconda3/share/tessdata",
                "/Users/inuit/miniconda3/envs/computervision/share/tessdata",
                os.path.expanduser("~/tessdata"),
            ]
        )

        for path in candidate_dirs:
            resolved = os.path.abspath(os.path.expanduser(path))
            if os.path.isdir(resolved) and os.path.exists(os.path.join(resolved, "eng.traineddata")):
                return resolved

        return None

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        top = ttk.Frame(main)
        top.pack(fill="x", pady=(0, 10))

        upload_button = ttk.Button(top, text="Upload Photo", command=self.upload_photo)
        upload_button.pack(side="left")
        run_button = ttk.Button(top, text="Run OCR", command=self.run_ocr)
        run_button.pack(side="left", padx=(10, 0))
        self._action_buttons = [upload_button, run_button]

        self.path_var = tk.StringVar(value="No file selected")
        ttk.Label(top, textvariable=self.path_var, wraplength=700).pack(side="left", padx=(12, 0))

        content = ttk.Frame(main)
        content.pack(fill="both", expand=True)

        left = ttk.Frame(content)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        ttk.Label(left, text="Preview").pack(anchor="w")
        self.preview_label = ttk.Label(left, text="Upload an image to see a preview")
        self.preview_label.pack(fill="both", expand=True, pady=(6, 0))

        right = ttk.Frame(content)
        right.pack(side="right", fill="both", expand=True)
        ttk.Label(right, text="Recognized text").pack(anchor="w")
        self.result_text = tk.Text(right, height=22, wrap="word", font=("Helvetica", 12))
        self.result_text.pack(fill="both", expand=True, pady=(6, 0))

    def upload_photo(self):
        file_path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp")],
        )
        if not file_path:
            return

        self.image_path = file_path
        self.path_var.set(file_path)
        image = cv2.imread(file_path)
        if image is None:
            messagebox.showerror("Error", "The selected file could not be read as an image.")
            return

        self.current_image = self._resize_for_processing(image)
        self._preprocessed_thresh = None
        self._preprocessed_source = None
        self._prepare_for_ocr(self.current_image)
        self._display_preview(self.current_image)
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", "Image loaded. Click 'Run OCR' to extract text.")

    def run_ocr(self):
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return

        if self._is_processing:
            return

        self._is_processing = True
        self._set_busy_state(True)
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", "Processing image...")

        self._ocr_thread = threading.Thread(target=self._run_ocr_in_background, daemon=True)
        self._ocr_thread.start()

    def _run_ocr_in_background(self):
        try:
            processed, text, annotated = self._ocr_with_boxes(self.current_image)
            self.root.after(0, lambda: self._finish_ocr(processed, text, annotated, None))
        except Exception as exc:
            self.root.after(0, lambda: self._finish_ocr(None, "", None, exc))

    def _finish_ocr(self, processed, text, annotated, error):
        self._is_processing = False
        self._set_busy_state(False)

        if error is not None:
            messagebox.showerror("OCR Error", f"OCR processing failed.\n\nDetails: {error}")
            self.result_text.delete("1.0", "end")
            self.result_text.insert("1.0", "OCR failed. Please try again.")
            return

        self.processed_image = processed
        self._display_preview(annotated)
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", text or "No readable text detected.")

    def _set_busy_state(self, busy):
        state = "disabled" if busy else "normal"
        cursor = "wait" if busy else ""
        for button in self._action_buttons:
            button.configure(state=state)
        self.root.configure(cursor=cursor)

    def _resize_for_processing(self, image):
        height, width = image.shape[:2]
        max_dimension = 1600
        if max(height, width) <= max_dimension:
            return image

        scale = max_dimension / float(max(height, width))
        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))
        return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    def _display_preview(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        target_width = 420
        scale = target_width / width
        target_height = max(1, int(height * scale))
        resized = cv2.resize(rgb, (target_width, target_height), interpolation=cv2.INTER_AREA)

        from PIL import Image, ImageTk

        pil_image = Image.fromarray(resized)
        photo = ImageTk.PhotoImage(pil_image)
        self.preview_label.configure(image=photo)
        self.preview_label.image = photo

    def _parse_confidence(self, value):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return 0
            try:
                return int(float(value))
            except ValueError:
                return 0
        return 0

    def _normalize_ocr_text(self, text):
        if not text:
            return ""

        lines = []
        for raw_line in text.splitlines():
            line = re.sub(r"[ \t]+", " ", raw_line).strip()
            if line:
                lines.append(line)
        return "\n".join(lines)

    def _prepare_for_ocr(self, image):
        if self._preprocessed_source is image and self._preprocessed_thresh is not None:
            return self._preprocessed_thresh

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.fastNlMeansDenoising(gray, None, 20, 7, 21)
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            10,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.bitwise_not(thresh)

        self._preprocessed_thresh = thresh
        self._preprocessed_source = image
        return thresh

    def _ocr_with_boxes(self, image):
        thresh = self._prepare_for_ocr(image)

        configs = ["--oem 3 --psm 6", "--oem 3 --psm 11", "--oem 3 --psm 3"]
        best_text = ""
        best_conf = -1
        best_data = None
        best_config = configs[0]

        for config in configs:
            text = pytesseract.image_to_string(thresh, config=config)
            cleaned = self._normalize_ocr_text(text)
            data = pytesseract.image_to_data(
                thresh,
                output_type=pytesseract.Output.DICT,
                config=config,
            )
            conf_values = [self._parse_confidence(v) for v in data.get("conf", [])]
            conf_score = sum(conf_values) / len(conf_values) if conf_values else 0
            score = len(cleaned) * 2 + conf_score
            if score > best_conf:
                best_conf = score
                best_text = cleaned
                best_data = data
                best_config = config

        annotated = image.copy()
        if best_data is not None:
            text_zones = self._build_text_zones(best_data, image, thresh)
            for zone in text_zones:
                x0, y0, x1, y1 = zone["bbox"]
                cv2.rectangle(annotated, (x0, y0), (x1, y1), (255, 0, 0), 2)

            zone_texts = []
            for zone in text_zones:
                x0, y0, x1, y1 = zone["bbox"]
                pad = 8
                x0 = max(0, x0 - pad)
                y0 = max(0, y0 - pad)
                x1 = min(image.shape[1], x1 + pad)
                y1 = min(image.shape[0], y1 + pad)
                cropped = image[y0:y1, x0:x1]
                if cropped.size == 0:
                    continue
                zone_text = self._normalize_ocr_text(pytesseract.image_to_string(cropped, config=best_config))
                if zone_text:
                    zone_texts.append(zone_text)
            best_text = "\n\n".join(zone_texts) if zone_texts else best_text

        return thresh, best_text, annotated

    def _build_text_zones(self, data, image, thresh):
        scale_x = image.shape[1] / thresh.shape[1]
        scale_y = image.shape[0] / thresh.shape[0]
        zones = {}

        block_nums = data.get("block_num", [])
        par_nums = data.get("par_num", [])
        lefts = data.get("left", [])
        tops = data.get("top", [])
        widths = data.get("width", [])
        heights = data.get("height", [])
        texts = data.get("text", [])
        confs = data.get("conf", [])

        for i in range(len(texts)):
            text = texts[i].strip()
            conf = self._parse_confidence(confs[i])
            if not text or conf < 40:
                continue

            try:
                block_num = int(block_nums[i])
                par_num = int(par_nums[i])
            except (ValueError, IndexError):
                continue

            x = int(lefts[i] * scale_x)
            y = int(tops[i] * scale_y)
            w = int(widths[i] * scale_x)
            h = int(heights[i] * scale_y)
            key = (block_num, par_num)

            if key not in zones:
                zones[key] = {
                    "bbox": [x, y, x + w, y + h],
                }
            else:
                zones[key]["bbox"][0] = min(zones[key]["bbox"][0], x)
                zones[key]["bbox"][1] = min(zones[key]["bbox"][1], y)
                zones[key]["bbox"][2] = max(zones[key]["bbox"][2], x + w)
                zones[key]["bbox"][3] = max(zones[key]["bbox"][3], y + h)

        ordered_zones = []
        for zone in zones.values():
            x0, y0, x1, y1 = zone["bbox"]
            if x1 - x0 < 12 or y1 - y0 < 12:
                continue
            ordered_zones.append({"bbox": [x0, y0, x1, y1]})

        ordered_zones.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
        return ordered_zones


def main():
    root = tk.Tk()
    OCRApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
