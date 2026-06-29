import os
import re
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
                pytesseract.pytesseract.tesseract_cmd = candidate
                return

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        top = ttk.Frame(main)
        top.pack(fill="x", pady=(0, 10))

        ttk.Button(top, text="Upload Photo", command=self.upload_photo).pack(side="left")
        ttk.Button(top, text="Run OCR", command=self.run_ocr).pack(side="left", padx=(10, 0))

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

        self.current_image = image
        self._display_preview(image)
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", "Image loaded. Click 'Run OCR' to extract text.")

    def run_ocr(self):
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return

        processed, text, annotated = self._ocr_with_boxes(self.current_image)
        self.processed_image = processed
        self._display_preview(annotated)
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", text or "No readable text detected.")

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

    def _ocr_with_boxes(self, image):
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

        configs = ["--oem 3 --psm 6", "--oem 3 --psm 11", "--oem 3 --psm 3"]
        best_text = ""
        best_conf = -1
        best_data = None
        best_config = configs[0]

        for config in configs:
            text = pytesseract.image_to_string(thresh, config=config)
            cleaned = re.sub(r"\s+", " ", text).strip()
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
            scale_x = image.shape[1] / thresh.shape[1]
            scale_y = image.shape[0] / thresh.shape[0]
            for i in range(len(best_data["text"])):
                text = best_data["text"][i].strip()
                conf = self._parse_confidence(best_data["conf"][i])
                if not text or conf < 40:
                    continue
                x = int(best_data["left"][i] * scale_x)
                y = int(best_data["top"][i] * scale_y)
                w = int(best_data["width"][i] * scale_x)
                h = int(best_data["height"][i] * scale_y)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(annotated, text, (x, max(0, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        return thresh, best_text, annotated


def main():
    root = tk.Tk()
    OCRApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
