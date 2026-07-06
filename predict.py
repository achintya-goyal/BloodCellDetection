from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CLASS_NAME_MAP: Dict[int, str] = {
    0: "Platelets",
    1: "RBC",
    2: "WBC",
}
SUMMARY_ORDER = ("RBC", "WBC", "Platelets")


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class InferenceSummary:
    detections: list[Detection]
    counts: Counter[str]
    total_cells: int
    average_confidence: float
    inference_time_ms: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run blood cell detection on a single image using an Ultralytics YOLO model."
    )
    parser.add_argument("image", type=Path, help="Path to the input image.")
    parser.add_argument(
        "--model",
        type=Path,
        default=find_default_model_path(),
        help="Path to the trained YOLO weights file. Defaults to the latest best.pt in runs/detect.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold for inference.",
    )
    parser.add_argument(
        "--line-width",
        type=int,
        default=2,
        help="Bounding box line thickness for the annotated output image.",
    )
    return parser.parse_args()


def find_default_model_path() -> Path:
    candidates = sorted(
        PROJECT_ROOT.glob("runs/detect/*/weights/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            "Could not find a trained best.pt under runs/detect/*/weights/. "
            "Pass --model explicitly once training finishes."
        )
    return candidates[0]


def validate_path(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} is not a file: {resolved}")
    return resolved


def load_model(model_path: Path) -> YOLO:
    return YOLO(str(model_path))


def resolve_class_names(model: YOLO) -> Dict[int, str]:
    # some models save names like 0,1,2 so map them to real class names
    raw_names = model.names
    names = raw_names if isinstance(raw_names, dict) else dict(enumerate(raw_names))

    resolved: Dict[int, str] = {}
    for class_id, name in names.items():
        normalized = str(name).strip()
        if normalized.isdigit() and int(normalized) in DEFAULT_CLASS_NAME_MAP:
            resolved[int(class_id)] = DEFAULT_CLASS_NAME_MAP[int(normalized)]
        elif int(class_id) in DEFAULT_CLASS_NAME_MAP and normalized == str(class_id):
            resolved[int(class_id)] = DEFAULT_CLASS_NAME_MAP[int(class_id)]
        else:
            resolved[int(class_id)] = normalized
    return resolved


def parse_result(result: object, class_names: Dict[int, str]) -> list[Detection]:
    boxes = result.boxes
    detections: list[Detection] = []
    if boxes is None:
        return detections

    xyxy = boxes.xyxy.cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    class_ids = boxes.cls.cpu().tolist()

    for box_coords, score, class_id in zip(xyxy, confidences, class_ids):
        x1, y1, x2, y2 = (int(round(value)) for value in box_coords)
        detections.append(
            Detection(
                class_name=class_names.get(int(class_id), f"class_{int(class_id)}"),
                confidence=float(score),
                box=(x1, y1, x2, y2),
            )
        )

    return detections


def run_inference(
    model: YOLO,
    image_path: Path,
    confidence: float,
) -> tuple[list[Detection], "cv2.typing.MatLike", float]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"OpenCV could not read image: {image_path}")

    return run_inference_on_array(model=model, image=image, confidence=confidence)


def run_inference_on_array(
    model: YOLO,
    image: "cv2.typing.MatLike",
    confidence: float,
) -> tuple[list[Detection], "cv2.typing.MatLike", float]:
    # only model prediction time from ultralytics
    result = model.predict(source=image, conf=confidence, verbose=False)[0]
    inference_time_ms = float(getattr(result, "speed", {}).get("inference", 0.0))
    class_names = resolve_class_names(model)
    detections = parse_result(result, class_names)
    return detections, image, inference_time_ms


def get_class_color(class_name: str) -> tuple[int, int, int]:
    palette = {
        "RBC": (50, 50, 220),
        "WBC": (40, 180, 60),
        "Platelets": (220, 120, 30),
    }
    return palette.get(class_name, (255, 255, 0))


def annotate_image(image: "cv2.typing.MatLike", detections: Iterable[Detection], line_width: int) -> "cv2.typing.MatLike":
    annotated = image.copy()
    overlay = annotated.copy()

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        color = get_class_color(detection.class_name)
        label = f"{detection.class_name} {round(detection.confidence * 100):.0f}%"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_width)

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            1,
        )
        text_y = max(y1 - 8, text_height + baseline + 4)
        cv2.rectangle(
            overlay,
            (x1, text_y - text_height - baseline - 4),
            (x1 + text_width + 6, text_y + 2),
            color,
            thickness=-1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 3, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0, annotated)
    return annotated


def count_detections(detections: Iterable[Detection]) -> Counter[str]:
    return Counter(detection.class_name for detection in detections)


def calculate_average_confidence(detections: Iterable[Detection]) -> float:
    detection_list = list(detections)
    if not detection_list:
        return 0.0
    return sum(detection.confidence for detection in detection_list) / len(detection_list)


def build_inference_summary(
    detections: list[Detection],
    inference_time_ms: float,
) -> InferenceSummary:
    counts = count_detections(detections)
    return InferenceSummary(
        detections=detections,
        counts=counts,
        total_cells=sum(counts.values()),
        average_confidence=calculate_average_confidence(detections),
        inference_time_ms=inference_time_ms,
    )


def analyze_image_path(model: YOLO, image_path: Path, confidence: float) -> tuple[InferenceSummary, "cv2.typing.MatLike"]:
    detections, image, inference_time_ms = run_inference(model, image_path, confidence)
    return build_inference_summary(detections, inference_time_ms), image


def analyze_image_array(
    model: YOLO,
    image: "cv2.typing.MatLike",
    confidence: float,
) -> tuple[InferenceSummary, "cv2.typing.MatLike"]:
    detections, prepared_image, inference_time_ms = run_inference_on_array(model, image, confidence)
    return build_inference_summary(detections, inference_time_ms), prepared_image


def save_annotated_image(image_path: Path, annotated_image: "cv2.typing.MatLike") -> Path:
    # save result in outputs folder
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUTS_DIR / f"{image_path.stem}_pred{image_path.suffix}"
    success = cv2.imwrite(str(output_path), annotated_image)
    if not success:
        raise IOError(f"Failed to save annotated image to: {output_path}")
    return output_path


def print_summary(counts: Counter[str]) -> None:
    for class_name in SUMMARY_ORDER:
        print(f"{class_name}: {counts.get(class_name, 0)}")
    print(f"Total Cells: {sum(counts.values())}")


# only run this part when predict.py is started directly
if __name__ == "__main__":
    args = parse_args()
    image_path = validate_path(args.image, "Input image")
    model_path = validate_path(args.model, "Model weights")

    model = load_model(model_path)
    summary, image = analyze_image_path(model, image_path, args.conf)
    annotated_image = annotate_image(image, summary.detections, args.line_width)
    output_path = save_annotated_image(image_path, annotated_image)

    print_summary(summary.counts)
    print(f"Saved annotated image to: {output_path}")
