#!/usr/bin/env python3
import argparse
import os
import sys

import cv2
import pytesseract


def configure_tesseract():
    candidates = [
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/usr/bin/tesseract",
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return


def detect_text_regions(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    data = pytesseract.image_to_data(
        thresh,
        output_type=pytesseract.Output.DICT,
        config="--psm 6",
    )

    annotated = frame.copy()
    extracted_lines = []

    for i in range(len(data["text"])):
        text = data["text"][i].strip()
        conf = int(data["conf"][i]) if data["conf"][i] else 0

        if conf < 30 or not text:
            continue

        x = data["left"][i]
        y = data["top"][i]
        w = data["width"][i]
        h = data["height"][i]

        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(annotated, text, (x, max(0, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        extracted_lines.append(text)

    return annotated, "\n".join(extracted_lines)


def process_image(image_path, output_path=None):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotated, text = detect_text_regions(image)
    print("Detected text:\n")
    print(text if text else "No text detected.")

    if output_path:
        cv2.imwrite(output_path, annotated)
        print(f"Saved annotated image to {output_path}")

    cv2.imshow("Text detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(source, output_path=None):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    if output_path:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    else:
        writer = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        annotated, text = detect_text_regions(frame)
        if text:
            print(text)

        if writer is not None:
            writer.write(annotated)

        cv2.imshow("Text detection", annotated)
        if cv2.waitKey(1) & 0xFF in {ord("q"), 27}:
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Detect text in images or video streams using OpenCV and Tesseract")
    parser.add_argument("input", nargs="?", default="0", help="Image path, video path, or camera index (default: 0)")
    parser.add_argument("--output", help="Optional output path for the annotated image/video")
    args = parser.parse_args()

    configure_tesseract()

    source = args.input
    if source is None or source == "0":
        source = 0

    if os.path.isfile(source):
        _, ext = os.path.splitext(source.lower())
        if ext in {".mp4", ".avi", ".mkv", ".mov", ".webm"}:
            process_video(source, args.output)
        else:
            process_image(source, args.output)
    else:
        try:
            int(source)
            process_video(int(source), args.output)
        except ValueError:
            print(f"Input '{source}' is not a valid file path or camera index.", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
