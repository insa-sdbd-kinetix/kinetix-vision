"""Comparer les repères bruts aux repères sur fond médian, caméra fixe."""
import json
import hashlib
from time import perf_counter

import cv2
import numpy as np

from reperes import ROOT, SHA, annotate, inspect_frame, save


def samples(video):
    cap = cv2.VideoCapture(str(video))
    images = []
    try:
        for index in range(90, 811, 90):
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise OSError(f"Position inaccessible : {video} / {index}")
            ok, frame = cap.read()
            if not ok:
                raise OSError(f"Lecture impossible : {video} / {index}")
            images.append(frame)
    finally:
        cap.release()
    return images


def variants(frames):
    # Le cinquième échantillon est l’image 450 du premier essai.
    start = perf_counter()
    stack = np.stack(frames, axis=-1)
    stack.partition(4, axis=-1)
    median = stack[..., 4].copy()
    median_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    blurred = cv2.GaussianBlur(median, (0, 0), 1.5)
    sharp = cv2.addWeighted(median, 1.6, blurred, -0.6, 0)
    sharp_ms = (perf_counter() - start) * 1000
    return [("brut", frames[4], 0), ("mediane", median, median_ms),
            ("mediane_nette", sharp, median_ms + sharp_ms)]


def compare(model, root):
    out = root / "calibration/test02"
    out.mkdir(parents=True, exist_ok=True)
    records, rows = [], []
    for name in ("V01", "V02", "V03", "V04"):
        start = perf_counter()
        frames = samples(root / "datasets/volliq" / name / f"{name}.mp4")
        read_ms = round(1000 * (perf_counter() - start), 1)
        row = []
        for label, image, cost in variants(frames):
            data = inspect_frame(model, image)
            records.append(dict(video=name, variante=label, lecture_9_ms=read_ms,
                                preparation_ms=round(cost, 1), **data))
            points = data["points"]
            view = annotate(image, points)
            save(out / f"{name}_{label}.jpg", view)
            if label == "mediane":
                save(out / f"{name}_fond.jpg", image)
            # Dessiner directement à la taille du montage pour garder les numéros lisibles.
            small = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
            scaled = [dict(p, x=p["x"] * 640 / image.shape[1],
                           y=p["y"] * 360 / image.shape[0]) for p in points]
            tile = annotate(small, scaled)
            tile = cv2.copyMakeBorder(tile, 34, 0, 0, 0, cv2.BORDER_CONSTANT)
            title = f"{name} | {label} | {len(points)} reperes"
            cv2.putText(tile, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, (255, 255, 255), 1, cv2.LINE_AA)
            row.append(tile)
            print(title, flush=True)
        rows.append(np.hstack(row))
    save(out / "comparaison02.jpg", np.vstack(rows))
    (out / "reperes02.json").write_text(json.dumps(records, indent=2, allow_nan=False),
                                       encoding="utf-8")
    print(out)


if __name__ == "__main__":
    weights = ROOT / "models/volley-ref-ai/yolo_court_keypoints.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Empreinte inattendue : {weights}")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != "pose":
        raise ValueError(f"Modèle inattendu : {model.task}")
    compare(model, ROOT)
