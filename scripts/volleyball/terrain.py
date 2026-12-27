"""Essai géométrique pour parquet clair, tracé sombre et vue depuis le fond."""
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path.home() / "kinetix-experiments/volleyball/calibration"
W, H = 1920, 1080
# Coordonnées en mètres, depuis le coin proche à gauche dans l'image.
CORNERS = np.float32([[0, 0], [9, 0], [9, 18], [0, 18]])
EDGES = np.float32([[[0, d], [9, d]] for d in (0, 6, 9, 12, 18)]
                   + [[[x, 0], [x, 18]] for x in (0, 9)])
NAMES = ["fond_proche", "attaque_proche", "centre", "attaque_lointaine",
         "fond_lointain", "gauche", "droite"]


def markings(image):
    """Réponse aux bandes foncées étroites sur un sol de teinte chaude."""
    b, g, r = cv.split(cv.GaussianBlur(image, (31, 31), 0).astype(np.int16))
    floor = (r > b + 9) & (g > b + 4) & (r > 115) & (r >= g - 3)
    z = cv.addWeighted(image[:, :, 2], .6, image[:, :, 1], .4, 0, dtype=cv.CV_32F)
    response = np.zeros_like(z)
    for k in (2, 4, 7):
        np.maximum(response[k:-k], np.minimum(z[:-2*k], z[2*k:]) - z[k:-k],
                   out=response[k:-k])
    response[:int(.425 * H)] = 0
    response[-12:] = 0
    return (floor * np.clip(response - 4, 0, 45) * 5).astype(np.uint8)


def peaks(mask, threshold, limit):
    """Hough puis ajustement local. Droites y = pente * (x - W/2) + ordonnée."""
    binary = (mask > threshold).astype(np.uint8)
    y, x = np.nonzero(binary)
    if not 200 < len(x) < .12 * mask.size:
        return []
    raw = cv.HoughLines(binary, 1, np.pi / 1800, 90)
    if raw is None:
        return []
    dx = x - W / 2
    lines = []
    for rho, theta in raw.reshape(-1, 2)[:500]:
        if abs(np.sin(theta)) < .55:
            continue
        k = -np.cos(theta) / np.sin(theta)
        p = rho / np.sin(theta) + W / 2 * k
        if any(abs(k-a)*500 + abs(p-b) < 16 for a, b in lines):
            continue
        for radius in (4, 2.4):
            keep = abs(y - k*dx - p) < radius
            if keep.sum() < 60 or np.ptp(x[keep]) < 100:
                break
            k, p = np.polyfit(dx[keep], y[keep], 1)
        else:
            if not any(abs(k-a)*500 + abs(p-b) < 9 for a, b in lines):
                lines.append((float(k), float(p)))
        if len(lines) >= limit:
            break
    return lines


def intersection(a, b):
    x = (b[1] - a[1]) / (a[0] - b[0])
    return np.array([x + W/2, a[0]*x + a[1]])


def candidates(lines):
    # Deux lignes de côté convergent vers v. Sur chaque côté, le rapport
    # (distance au fond proche)/(distance à v) est proportionnel à la
    # profondeur réelle. Le fond opposé est à 3 fois les 6 m de l'attaque.
    for near in lines[:9]:
        if not .035 < abs(near[0]) < .32 or not .6*H < near[1] < .95*H:
            continue
        sides = [line for line in lines if line[0]*near[0] < 0 and abs(line[0]) > .06]
        for a, b in combinations(sides, 2):
            if abs(a[0]-b[0]) < .09:
                continue
            v = intersection(a, b)
            if not 0 < v[1] < .56*H:
                continue
            p, q = sorted((intersection(near, a), intersection(near, b)), key=lambda t:t[0])
            if not (-60 < p[0] < W*.55 and W*.45 < q[0] < W+60
                    and W*.25 < q[0]-p[0] < W*.85 and max(p[1],q[1]) < H):
                continue
            left, right = (a,b) if intersection(near,a)[0] < q[0] else (b,a)
            for att in lines[:20]:
                if not (.22 < att[0]/near[0] < .96 and 70 < near[1]-att[1] < 320):
                    continue
                u = intersection(near, att)
                # Focale plausible sous hypothèse de pixels carrés et centre optique centré.
                center = [W/2, H/2]
                f2 = -(v-center) @ (u-center)
                if not (W*.38)**2 < f2 < (W*2)**2:
                    continue
                t, s = [(origin[1]-intersection(line,att)[1]) / (origin[1]-v[1])
                        for origin, line in ((p,left),(q,right))]
                if min(t,s) < .1 or max(t,s) > .65:
                    continue
                far = [origin + (v-origin)*3*d/(1+2*d) for origin,d in ((p,t),(q,s))]
                quad = np.float32([p,q,far[1],far[0]])
                if not cv.isContourConvex(quad) or cv.contourArea(quad) < 90000:
                    continue
                mat = cv.getPerspectiveTransform(CORNERS, quad)
                # Les axes métriques doivent avoir le même facteur d'échelle.
                basis = mat[:2,:2] - np.outer(center, mat[2,:2])
                norms = np.sqrt((basis**2).sum(axis=0) + f2 * mat[2,:2]**2)
                ratio = norms[0]/norms[1]
                if .72 < ratio < 1.4:
                    yield mat, abs(np.log(ratio))


def project(mat, points=EDGES):
    return cv.perspectiveTransform(points.reshape(-1,1,2), mat).reshape(points.shape)


def evaluate(mask):
    low = peaks(mask, 40, 30)
    high = peaks(mask, 100, 14)
    lines = list(dict.fromkeys(low[:8] + high[:8] + low[8:] + high[8:]))
    support = cv.GaussianBlur(mask, (5,5), 1.2)
    result = []
    frac = np.linspace(.03, .97, 150)[None,:,None]
    for mat, penalty in candidates(lines):
        edges = project(mat)
        samples = edges[:,0:1] + (edges[:,1:2]-edges[:,0:1])*frac
        vals = cv.remap(support, samples.astype(np.float32), None, cv.INTER_LINEAR)
        scores = np.minimum(vals/42, 1).mean(axis=1)
        rank = scores @ [1,1,.6,.7,.25,1,1] - penalty
        result.append((rank, mat, scores))
    return sorted(result, key=lambda x:-x[0])


def refine(mask, mat):
    """Recaler les sept lignes ensemble par petits déplacements perpendiculaires."""
    frac = np.linspace(.03, .97, 150, dtype=np.float32)[None,:,None]
    grid = EDGES[:,0:1] + (EDGES[:,1:2]-EDGES[:,0:1])*frac
    original = project(mat, CORNERS)
    quad = original.copy()
    field = cv.GaussianBlur(np.minimum(mask, 110), (5,5), 1).astype(np.float32)
    for radius in (6, 5, 4, 3, 3):
        pixels = project(mat, grid)
        normal = (pixels[:,-1:] - pixels[:,:1])[:,:,::-1] * np.float32([-1,1])
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        offsets = np.arange(-radius, radius+1, dtype=np.float32)
        coords = pixels[:,:,None,:] + normal[:,:,None,:]*offsets[:,None]
        vals = cv.remap(field, coords.reshape(-1,len(offsets),2), None, cv.INTER_LINEAR)
        weights = vals**2 * np.exp(-2*(offsets/radius)**2)
        target = (weights @ offsets)/(weights.sum(1)+1)
        strength = np.minimum(1, vals.max(1)/35)
        columns = []
        for delta in np.eye(8, dtype=np.float32):
            trial = cv.getPerspectiveTransform(CORNERS, quad+delta.reshape(4,2))
            columns.append(((project(trial, grid)-pixels)*normal).sum(2).ravel())
        system = np.vstack([np.column_stack(columns)*strength[:,None], np.eye(8)])
        rhs = np.r_[target*strength, (original-quad).ravel()]
        step = np.linalg.lstsq(system, rhs, rcond=None)[0]
        quad += step.reshape(4,2)
        mat = cv.getPerspectiveTransform(CORNERS, quad)
    return mat


def draw(image, segments, scores):
    canvas = image.copy()
    for (a,b), score in zip(segments, scores):
        color = (96,255,30) if score >= .5 else (0,155,255)
        count = max(1, int(np.linalg.norm(b-a)/22))
        for i in range(count):
            start = np.rint(a+(b-a)*i/count).astype(int)
            end = np.rint(a+(b-a)*(i+.62)/count).astype(int)
            cv.line(canvas, start, end, (44,31,16), 4, cv.LINE_AA)
            cv.line(canvas, start, end, color, 2, cv.LINE_AA)
    return canvas


def save(path, image):
    if not cv.imwrite(str(path), image, [cv.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(path)


def process(path, out):
    name = path.stem.split("_")[0]
    image = cv.imread(str(path))
    if image is None or image.shape[:2] != (H,W):
        raise ValueError(f"{path} doit être lisible en 1920 × 1080")
    start = time.perf_counter()
    mask = markings(image)
    results = evaluate(mask)
    record = dict(source=path.name, valide=False, hypotheses=len(results))
    overlay = image.copy()
    plan = np.zeros((550,1000,3), np.uint8)
    if results and results[0][0] >= 2.8:
        mat = refine(mask, results[0][1])
        edges = project(mat)
        # Fraction des échantillons proches d'un marquage sombre.
        # Ce critère interne ne mesure ni une probabilité ni une erreur en mètres.
        points = np.linspace(edges[:,0], edges[:,1], 200, axis=1, dtype=np.float32)
        support = cv.dilate(mask, cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
        scores = (cv.remap(support, points, None, cv.INTER_NEAREST)>40).mean(1)
        record.update(statut="hypothese", appui=dict(zip(NAMES, scores.tolist())),
                      coins_px=project(mat,CORNERS).tolist(), coins_m=CORNERS.tolist(),
                      image_vers_metres=np.linalg.inv(mat).tolist())
        overlay = draw(image, edges, scores)
        scale = np.float64([[0,50,50],[50,0,50],[0,0,1]])
        plan = cv.warpPerspective(image, scale @ np.linalg.inv(mat), (1000,550))
        save(out / f"{name}_sol.jpg", plan)
        plan = draw(plan, project(scale), scores)
        weak = [n for n,s in zip(NAMES,scores) if s < .5]
        message = "A verifier : " + (", ".join(weak) or "toutes les lignes ont un appui")
    else:
        record.update(statut="aucune_hypothese")
        message = "Aucune geometrie suffisante"
    record["duree_ms"] = round((time.perf_counter()-start)*1000)
    print(name, message, record.get("appui",""), record["duree_ms"], "ms")
    save(out / f"{name}_lignes.jpg", overlay)
    row = np.full((486,1760,3), (40,32,18), np.uint8)
    row[55:455,:960] = cv.resize(overlay[280:1080], (960,400), interpolation=cv.INTER_AREA)
    row[35:475,960:] = cv.resize(plan, (800,440), interpolation=cv.INTER_AREA)
    cv.putText(row, name+"    "+message, (20,32), cv.FONT_HERSHEY_SIMPLEX,
               .73, (250,250,250), 2, cv.LINE_AA)
    return row, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"test02")
    parser.add_argument("--out", type=Path, default=ROOT/"test03")
    args = parser.parse_args()
    files = sorted(p for p in args.input.glob("*_fond.*")
                   if p.suffix.lower() in {".jpg",".webp",".png",".jpeg"})
    if not files:
        parser.error(f"Aucun fond dans {args.input}")
    if len({p.stem.split('_')[0] for p in files}) != len(files):
        parser.error("Garder un seul fond par identifiant vidéo")
    args.out.mkdir(parents=True, exist_ok=True)
    header = np.full((74,1760,3), (40,32,18), np.uint8)
    for x,label,color in [(20,"TEST 03    /    Volley    +    Hypotheses au sol", (255,255,255)),
                          (790,"Vert : appui >= 50 %", (96,255,30)),
                          (1200,"Orange : appui < 50 %", (0,155,255))]:
        cv.putText(header,label,(x,48),cv.FONT_HERSHEY_SIMPLEX,.9,color,2,cv.LINE_AA)
    rows, records = zip(*(process(p,args.out) for p in files))
    save(args.out/"comparaison03.jpg", np.vstack([header,*rows]))
    (args.out/"hypotheses.json").write_text(json.dumps(records,indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
