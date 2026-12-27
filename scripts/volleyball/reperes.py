"""Diagnostic local des repères VOLLEY-REF AI sur quatre clips VolliQ."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "kinetix-experiments/volleyball"
SHA = "d94d5c4e5c9344e5b8ef89c41f76c2912751f38ed8ae281dc8f380928329ec88"


def inspect_frame(model, image):
    start = time.perf_counter()
    result = model.predict(image, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
    elapsed = round(1000 * (time.perf_counter() - start), 1)
    data = {"ms": elapsed, "terrain": None, "points": []}
    if result.boxes is None or not len(result.boxes):
        return data
    idx = int(result.boxes.conf.argmax().item())
    data["terrain"] = float(result.boxes.conf[idx].item())
    kp = result.keypoints
    if kp is None:
        raise ValueError("Le modèle ne retourne aucun tableau de repères.")
    coords = kp.xy[idx].cpu().numpy()
    scores = kp.conf[idx].cpu().numpy() if kp.conf is not None else [None] * len(coords)
    for i, ((x, y), score) in enumerate(zip(coords, scores)):
        if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]) or (x == y == 0):
            continue
        if score is not None and not 0.30 <= float(score) <= 1:
            continue
        data["points"].append(dict(id=i, x=float(x), y=float(y),
                                   score=None if score is None else float(score)))
    return data


def annotate(image, points):
    out = image.copy()
    scale = out.shape[1] / 960
    for p in points:
        x, y = round(p["x"]), round(p["y"])
        score = p["score"]
        color = (255, 255, 255) if score is None else (
            (0, 255, 0) if score >= 0.7 else (0, 165, 255)
        )
        cv2.circle(out, (x, y), max(3, round(5 * scale)), color, -1)
        pos = (min(x + 9, out.shape[1] - 50), max(y - 6, 32))
        for ink, width in [((0, 0, 0), 5), (color, 2)]:
            cv2.putText(out, str(p["id"]), pos, cv2.FONT_HERSHEY_SIMPLEX,
                        0.65 * scale, ink, width, cv2.LINE_AA)
    return out


def save(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(f"Écriture impossible dans {path}")


def run(model, root, output):
    output.mkdir(parents=True, exist_ok=True)
    records, rows = [], []
    for name in ("V01", "V02", "V03", "V04"):
        video = root / "datasets/volliq" / name / f"{name}.mp4"
        cap = cv2.VideoCapture(str(video))
        row = []
        try:
            if not cap.isOpened():
                raise OSError(f"Vidéo inaccessible : {video}")
            for index in (90, 450, 810):
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise OSError(f"Position inaccessible : {video} / {index}")
                ok, image = cap.read()
                if not ok:
                    raise OSError(f"Lecture impossible : {video} / {index}")
                data = inspect_frame(model, image)
                records.append(dict(video=name, frame=index, **data))
                marked = annotate(image, data["points"])
                save(output / f"{name}_{index}.jpg", marked)
                tile = cv2.resize(marked, (640, 360), interpolation=cv2.INTER_AREA)
                title = f"{name} | image {index} | {len(data['points'])} reperes"
                print(title, data["ms"], "ms", flush=True)
                tile = cv2.copyMakeBorder(tile, 34, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(tile, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 1, cv2.LINE_AA)
                row.append(tile)
        finally:
            cap.release()
        rows.append(np.hstack(row))
    save(output / "comparaison.jpg", np.vstack(rows))
    (output / "reperes.json").write_text(
        json.dumps(records, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    weights = args.root / "models/volley-ref-ai/yolo_court_keypoints.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Empreinte différente du fichier initial : {weights}")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != "pose":
        raise ValueError(f"Modèle inattendu : {model.task}")
    run(model, args.root, args.out or args.root / "calibration/test01")


if __name__ == "__main__":
    main()
