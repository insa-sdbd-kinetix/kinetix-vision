"""Étude 06. Cadrages fixes 1920 × 1080. Les annotations servent à évaluer."""
import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from essai05 import ASSETS, ROOT, contour, errors, median, overlay, sample
from terrain import CORNERS, evaluate, project, refine, save


def surface(image):
    """Distance à la chrominance dominante dans la partie centrale du sol."""
    lab = cv.cvtColor(image, cv.COLOR_BGR2YCrCb)
    patch = lab[745:820:4, 690:1230:4]
    mid = np.median(patch,axis=(0,1))
    diff = cv.absdiff(lab,tuple(map(float,mid)))
    y,u,v = cv.split(diff)
    threshold = np.clip(np.percentile(cv.max(u,v)[745:820:4,690:1230:4],65)*2,30,45)
    return ((cv.max(u,v)<threshold)&(y<95)).astype(np.uint8)


def diagonal(image):
    floor = surface(cv.GaussianBlur(image,(31,31),0))
    z = cv.cvtColor(image,cv.COLOR_BGR2GRAY).astype(np.float32)
    result = []
    for polarity in (1,-1):
        field = np.zeros_like(z)
        for k in (2,4,7):
            a = z[k:-k]
            np.maximum(field[k:-k],np.minimum((z[:-2*k]-a)*polarity,(z[2*k:]-a)*polarity),
                       out=field[k:-k])
        field[:459] = 0
        field[-12:] = 0
        mask = (floor*np.clip(field-4,0,45)*5).astype(np.uint8)
        found = evaluate(mask)
        if found:
            score,mat,_ = found[0]
            width = np.linalg.norm(np.diff(project(mat,CORNERS)[:2],axis=0))
            if score >= 2.8:
                result.append((score*width,mat,mask))
    if not result:
        raise ValueError("géométrie indéterminée")
    _,mat,mask = max(result,key=lambda t:t[0])
    corners = project(refine(mask,mat),CORNERS)
    competing = any(np.linalg.norm(project(h,CORNERS)-corners,axis=1).max()>65
                    and rank >= .85*max(r[0] for r in result) for rank,h,_ in result)
    return corners, {"conflit":bool(competing)}


def edge(image, a, b):
    """Crête locale claire, sombre ou colorée entre les deux côtés du trait."""
    direction = (b-a)/np.linalg.norm(b-a)
    normal = np.float32([-direction[1],direction[0]])
    t = np.linspace(.035,.965,160,dtype=np.float32)
    base = a+t[:,None]*(b-a)
    off = np.arange(-26,27,dtype=np.float32)
    coords = base[:,None,:]+off[None,:,None]*normal
    strip = cv.remap(image,coords,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    strip = cv.GaussianBlur(strip,(3,1),.6).astype(np.float32)
    response = np.zeros((len(t),37),np.float32)
    for k in (3,5,8):
        mid = strip[:,8:-8]
        contrast = np.maximum(0,(mid-strip[:,8-k:45-k])*(mid-strip[:,8+k:45+k]))
        response = np.maximum(response,np.sqrt(contrast.mean(axis=2)))
    # Rechercher une droite légèrement inclinée, sans imposer l'horizontale.
    shifts = np.arange(-16,17,dtype=np.float32)
    start,end = np.meshgrid(shifts,shifts)
    grid = (1-t)*start.reshape(-1,1)+t*end.reshape(-1,1)
    values = response[np.arange(len(t)),np.rint(grid).astype(int)+18]
    scores = np.minimum(values/36,1).mean(1)-.004*np.abs(grid).mean(1)
    j = int(scores.argmax())
    if scores[j]<.29:
        return np.array([a,b]),float(scores[j])
    close = np.abs(off[None,8:-8]-grid[j,:,None])<2.1
    weights = np.minimum(response,65)**2*close
    targets = weights@off[8:-8]/(weights.sum(1)+1e-6)
    delta = np.polyfit(t,targets,1,w=np.minimum(weights.sum(1)/800,1))
    return np.array([a,b])+np.polyval(delta,[0,1])[:,None]*normal,float(scores[j])


def align(image, q):
    lines, support = zip(*(edge(image,q[i],q[(i+1)%4]) for i in range(4)))
    equations = [np.cross(np.r_[a,1],np.r_[b,1]) for a,b in lines]
    pts = np.array([np.cross(equations[j-1],equations[j]) for j in range(4)])
    if np.min(abs(pts[:,2]))<1e-6:
        raise ValueError("intersection dégénérée")
    new = np.float32(pts[:,:2]/pts[:,2:])
    if not cv.isContourConvex(new) or np.linalg.norm(new-q,axis=1).max()>40:
        raise ValueError("déplacement excessif")
    return new,support


def adaptive(image, oblique):
    if oblique:
        return diagonal(image)
    q = contour(surface(image))
    initial = q.copy()
    new,scores = align(image,q)
    return new, dict(appuis=list(scores),initial=initial.tolist())


def measure(fn,*args):
    start,cpu = time.perf_counter(),time.process_time()
    value = fn(*args)
    return value,dict(cpu_ms=round((time.process_time()-cpu)*1000,1),
                      elapsed_ms=round((time.perf_counter()-start)*1000,1))


def evaluate_view(image,name,view,out):
    from essai05 import baseline, color

    oblique = name.startswith("V")
    if image is None or image.shape[:2] != (1080,1920):
        raise ValueError(f"{name} nécessite une image 1920 × 1080")
    data = {"vue":name,"validation":False}
    panels = []
    for label in ["reference","adaptatif"]:
        row = data[label] = {}
        panel = image.copy()
        try:
            if label == "reference":
                if oblique:
                    mat,cost = measure(baseline,image)
                else:
                    quad,cost = measure(color,image)
                    mat = cv.getPerspectiveTransform(CORNERS,quad)
            else:
                (quad,info),cost = measure(adaptive,image,oblique)
                mat = cv.getPerspectiveTransform(CORNERS,quad)
                row.update(info)
                row["a_verifier"] = bool(info.get("conflit") or min(info.get("appuis",[1]))<.5)
            if not np.isfinite(mat).all() or np.linalg.matrix_rank(mat)<3:
                raise ValueError("projection invalide")
            row.update(cost,coins=project(mat,CORNERS).tolist())
            # Les clics interviennent uniquement après estimation.
            row.update(errors(mat,view["rows"]))
            panel = overlay(image,mat)
            title = f"{name}   /   {label}   /   {row['mean_cm']:.2f} cm"
            if row.get("a_verifier"):
                title += "   /   a verifier"
            save(out/f"{name}_{label}.jpg",panel)
        except (ValueError,cv.error,np.linalg.LinAlgError) as exc:
            row["echec"] = str(exc)
            title = f"{name}   /   {label}   /   echec"
        print(title,flush=True)
        crop = panel[370:] if oblique else panel[340:]
        small = cv.resize(crop,(800,round(len(crop)*800/1920)),interpolation=cv.INTER_AREA)
        tile = cv.copyMakeBorder(small,44,4,0,4,cv.BORDER_CONSTANT,value=(40,34,14))
        cv.putText(tile,title,(14,30),cv.FONT_HERSHEY_SIMPLEX,.7,(240,246,246),2,cv.LINE_AA)
        panels.append(tile)
    return data,np.hstack(panels)


def main():
    import resource
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=ASSETS)
    parser.add_argument("--fonds",type=Path,default=ROOT/"calibration/test02")
    parser.add_argument("--out",type=Path,default=ROOT/"calibration/test06")
    parser.add_argument("controles",type=Path,nargs=2)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    views = {v["name"]:v for file in args.controles for v in json.loads(file.read_text())}
    records,panels = [],[]
    for name in ("V01","V02","V03","V04","back_view","single_rally"):
        if name not in views or not any("cm" in t for t in views[name]["rows"]):
            raise ValueError(f"Contrôles manquants pour {name}")
        if name.startswith("V"):
            path = next((args.fonds/f"{name}_fond.{ext}" for ext in ("jpg","webp","png")
                         if (args.fonds/f"{name}_fond.{ext}").is_file()),None)
            if not path:
                raise FileNotFoundError(f"{args.fonds}/{name}_fond.jpg")
            image = cv.imread(str(path))
        else:
            image = median(sample(args.assets/(name+".mp4"),[9])[9])
        row,panel = evaluate_view(image,name,views[name],args.out)
        records.append(row)
        panels.append(panel)
    save(args.out/"comparaison06.jpg",np.vstack(panels))
    result = dict(vues=records,pic_processus_Kio=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (args.out/"rapport06.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(args.out)


if __name__=="__main__":
    main()
