"""Comparaison hors production. CPU, un thread OpenCV, sans modèle."""
import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

from terrain import CORNERS, EDGES, evaluate, markings, project, refine, save

ROOT = Path.home() / "kinetix-experiments/volleyball"
ASSETS = Path("/mnt/c/Users/mambe/A-2026/VolleyVision/Stage I - Volleyball/assets")
cv.setNumThreads(1)


def fit(x, y, minimum):
    if len(x) < minimum:
        raise ValueError("bord trop court")
    line = cv.fitLine(np.float32(np.column_stack((x, y))), cv.DIST_WELSCH, 0, .01, .01).ravel()
    k = float(line[1]/line[0])
    offset = line[3]-k*line[2]
    selected = abs(y-k*x-offset) < 5
    if selected.sum() < minimum:
        raise ValueError("bord peu soutenu")
    return np.polyfit(x[selected], y[selected], 1)


def color(image):
    """Tracé blanc sur zone orange ou rouge. Fonctionne en vue arrière ou latérale."""
    b, g, r = cv.split(image.astype(np.int16))
    mask = ((r-g > 30) & (r-b > 30) & (r > 130)).astype(np.uint8)
    return contour(mask)


def contour(mask):
    mask[:360] = 0
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5,11),np.uint8))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((13,55),np.uint8))
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if len(stats) < 2 or stats[1:,4].max() < 140000:
        raise ValueError("aucune zone orange suffisante")
    m = labels == (1+stats[1:,4].argmax())
    x = np.where(m.any(0))[0]
    x = x[len(x)//4:3*len(x)//4]
    top = fit(x, m[:,x].argmax(0), 200)
    bottom = fit(x, 1079-m[::-1,x].argmax(0), 200)
    y0,y1 = [np.polyval(line,960) for line in (top,bottom)]
    if y1-y0 < 120:
        raise ValueError("hauteur insuffisante")
    y = np.arange(int(y0)+12,int(y1)-12)
    sides = []
    for side in (m,m[:,::-1]):
        d = side[y].argmax(1)
        valid = d > 3
        k,t = fit(y[valid],d[valid],max(45,int(len(y)*.33)))
        sides.append((k,t) if len(sides)==0 else (-k,1919-t))
    def corner(edge, side):
        k,t = side
        v = (edge[0]*t+edge[1])/(1-edge[0]*k)
        return [k*v+t,v]
    q = np.float32([corner(edge,sides[j]) for edge,j in
                    [(bottom,0),(bottom,1),(top,1),(top,0)]])
    if not cv.isContourConvex(q) or q[:,0].min() < 0 or q[:,0].max() >= 1920:
        raise ValueError("terrain tronqué ou ambigu")
    return q


def sample(path, counts):
    cap = cv.VideoCapture(str(path))
    n = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if n < max(counts):
        cap.release()
        raise ValueError(f"vidéo absente ou courte : {path}")
    frames = {}
    groups = {c: np.rint(np.linspace(.1,.9,c)*n).astype(int) for c in counts}
    try:
        position = 0
        for i in sorted(set(np.concatenate(list(groups.values())))):
            while position < i:
                if not cap.grab():
                    raise ValueError(f"Lecture interrompue à {position}")
                position += 1
            position += 1
            ok,image = cap.read()
            if not ok:
                raise ValueError(f"image {i} illisible")
            frames[i] = image
    finally:
        cap.release()
    return {c:[frames[j] for j in indices] for c,indices in groups.items()}


def median(frames):
    stack = np.stack(frames,axis=-1)
    stack.partition(len(frames)//2,axis=-1)
    return stack[...,len(frames)//2].copy()


def adjust(image, mat, robust=False):
    """Affiner les pics d'intensité à précision fractionnaire, puis ajuster les lignes."""
    u = np.linspace(.035,.965,120)[None,:,None]
    world = EDGES[:,0:1]+u*(EDGES[:,1:2]-EDGES[:,0:1])
    pixels = project(mat,world)
    normal = (pixels[:,-1:]-pixels[:,:1])[:,:,::-1]*[-1,1]
    normal /= np.linalg.norm(normal,axis=2,keepdims=True)
    offsets = np.arange(-4,5)
    xy = pixels[:,:,None,:]+normal[:,:,None,:]*offsets[:,None]
    gray = cv.GaussianBlur(cv.cvtColor(image,cv.COLOR_BGR2GRAY),(3,3),.7)
    values = cv.remap(gray,np.float32(xy.reshape(-1,9,2)),None,cv.INTER_LINEAR).astype(float)
    idx = np.arange(len(values))
    mid = np.argmin(values[:,1:-1],1)+1
    a,b,c = [values[idx,mid+j] for j in (-1,0,1)]
    contrast = np.minimum(values[:,0],values[:,-1])-b
    valid = (contrast>6)&(a+c-2*b>.8)&(a>=b)&(c>=b)
    if valid.sum()<90:
        raise ValueError("peu de pics mesurables")
    shift = mid-4 + .5*(a-c)/np.maximum(.8,a+c-2*b)
    initial = project(mat,CORNERS).ravel().astype(float)
    def residual(q):
        candidate = cv.getPerspectiveTransform(CORNERS,np.float32(q.reshape(4,2)))
        diff = ((project(candidate,world)-pixels)*normal).sum(2).ravel()
        return np.r_[(diff-shift)[valid],q-initial]
    solution = least_squares(residual, initial, diff_step=1e-5,
                            loss="soft_l1" if robust else "linear", f_scale=.65,
                            bounds=(initial-6,initial+6),max_nfev=15)
    return cv.getPerspectiveTransform(CORNERS,np.float32(solution.x.reshape(4,2)))


def errors(mat, rows):
    pts = [p for p in rows if "cm" in p]
    if not pts:
        return {}
    coords = np.array([[p["u"],p["w"]] for p in pts])
    expected = [[p["x"],p["y"]] for p in pts]
    values = 100*np.linalg.norm(project(np.linalg.inv(mat),coords)-expected,axis=1)
    return dict(n=len(pts),mean_cm=float(values.mean()),max_cm=float(values.max()),
                within25=int((values<=25).sum()))


def baseline(image):
    mask = markings(image)
    results = evaluate(mask)
    if not results or results[0][0]<2.8:
        raise ValueError("aucune projection")
    return refine(mask,results[0][1])


def transverse(image, mat):
    """Contrôle des 3 lignes intérieures, sans utilisation pour estimer les coins."""
    gray = cv.cvtColor(image,cv.COLOR_BGR2GRAY).astype(np.float32)
    depths = np.arange(-.65,.651,.01)
    out = []
    for d in (6,9,12):
        grid = np.stack(np.meshgrid(np.linspace(.4,8.6,130),depths+d),-1)
        vals = cv.remap(gray,np.float32(project(mat,grid)),None,cv.INTER_LINEAR)
        contrast = vals[10:-10]-(vals[:-20]+vals[20:])*.5
        support = (contrast>12).mean(1)
        j = int(support.argmax())
        out.append(dict(depth=d,support=round(float(support[j]),3),
                        offset_cm=round(float(depths[j+10]*100)) if support[j]>=.25 else None))
    return out


def orange_mat(quad, lateral):
    return cv.getPerspectiveTransform(CORNERS,np.roll(quad,-1,axis=0) if lateral else quad)


def overlay(image, mat):
    result = image.copy()
    for j,(a,b) in enumerate(project(mat)):
        for t in np.arange(0,1,.04):
            p,q = [np.rint(a+(b-a)*s).astype(int) for s in (t,t+.024)]
            cv.line(result,p,q,(30,25,10),6,cv.LINE_AA)
            cv.line(result,p,q,(30,240,255) if j in (1,2,3) else (255,245,30),3,cv.LINE_AA)
    return result


def measure(log,key,fn,*args):
    start,cpu = time.perf_counter(),time.process_time()
    try:
        return fn(*args)
    finally:
        log[key] = dict(wall_ms=round((time.perf_counter()-start)*1000,1),
                        cpu_ms=round((time.process_time()-cpu)*1000,1))


def volleyvision(args,out):
    from controle04 import PAGE, encode
    records,panels,views = [],[],[]
    for name in ("back_view","single_rally","rally_women"):
        path = args.assets/(name+".mp4")
        side = name=="rally_women"
        if not path.exists():
            records.append(dict(video=name,echec="absent"))
            print("Absent",path)
            continue
        counts = [3] if side else [3,9,15]
        read = {}
        batch = measure(read,"lecture_commune",sample,path,counts)
        for n in counts:
            log = {}
            row = dict(video=name,n=n,times=log,valid=False)
            records.append(row)
            if n==counts[0]:
                log.update(read)
            frames = batch[n]
            bg = frames[0] if side else measure(log,"mediane",median,frames)
            samples = []
            for j,im in enumerate([frames[0],frames[n//2],frames[-1]]):
                try:
                    samples.append(measure(log,f"sonde{j}",color,im).tolist())
                except ValueError:
                    samples.append(None)
            row["sondes_px"] = samples
            show = bg
            try:
                q = measure(log,"contour",color,bg)
                mat = orange_mat(q,side)
                checks = measure(log,"controle",transverse,bg,mat)
                row.update(coins_px=q.tolist(),lignes=checks)
                row["ecart_sondes_px"] = [round(float(np.linalg.norm(q-s,axis=1).max()),1)
                                          if s else None for s in samples]
                show = overlay(bg,mat)
                if n==9:
                    views.append(dict(name=name,matrix=np.linalg.inv(mat).tolist(),images={
                        "Début":encode(frames[0]),"Milieu":encode(frames[n//2]),
                        "Fin":encode(frames[-1]),"Fond médian":encode(bg)}))
                print(name,n,[v['offset_cm'] for v in checks],row['ecart_sondes_px'])
            except ValueError as exc:
                row["echec"] = str(exc)
            save(out/f"{name}_{n}.jpg",show)
            if n==9 or side:
                p = np.full((414,1440,3),(44,35,18),np.uint8)
                for x,im in [(0,frames[0]),(720,show)]:
                    p[54:,x:x+720] = cv.resize(im[120:],(720,360),interpolation=cv.INTER_AREA)
                for x,title in [(18,name+"    /    10 %"),(735,"Vue laterale   /   image seule" if side else "Fond median   /   9 images")]:
                    cv.putText(p,title,(x,36),cv.FONT_HERSHEY_SIMPLEX,.85,(245,250,250),2,cv.LINE_AA)
                panels.append(p)
                if side:
                    save(out/"zoom.jpg",np.hstack([cv.resize(f,(640,360)) for f in frames]))
    if views:
        (out/"controle05.html").write_text(PAGE.replace("__DATA__",json.dumps(views)).replace("controle04.json","controle05.json").replace("Contrôle 04","Contrôle 05"),encoding="utf-8")
    if panels:
        save(out/"volleyvision05.jpg",np.vstack(panels))
    return records


def volliq(args):
    records = []
    for view in json.loads(args.clicks.read_text()):
        name = view["name"]
        if not name.isalnum():
            raise ValueError(name)
        counts = [9] if args.fonds else [3,9,15]
        read = {}
        if not args.fonds:
            path = args.root/"datasets/volliq"/name/(name+".mp4")
            batch = measure(read,"lecture_commune",sample,path,counts)
        for n in counts:
            times = {}
            rec = dict(video=name,n=n,times=times)
            records.append(rec)
            try:
                if args.fonds:
                    file = next(args.fonds.glob(name+"_fond.*"))
                    image = cv.imread(str(file))
                else:
                    if n==counts[0]:
                        times.update(read)
                    image = measure(times,"mediane",median,batch[n])
                if image is None or image.shape[:2] != (1080,1920):
                    raise ValueError("fond absent ou format inattendu")
                initial = measure(times,"reference",baseline,image)
                for key in ["reference","B","BC"]:
                    try:
                        mat = initial if key=="reference" else measure(
                            times,key,adjust,image,initial,key=="BC")
                        rec[key] = errors(mat,view["rows"])
                        print(name,n,key,rec[key])
                    except ValueError as exc:
                        rec[key] = dict(echec=str(exc))
            except (ValueError, StopIteration) as exc:
                rec["echec"] = str(exc) or "fond introuvable"
                print(name,n,rec["echec"])
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=ASSETS)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--fonds",type=Path,help="Fonds existants, sans reconstruire 9 et 15")
    parser.add_argument("--clicks",type=Path,required=True)
    args = parser.parse_args()
    out = args.root/"calibration/test05"
    out.mkdir(exist_ok=True,parents=True)
    report = {"volliq":volliq(args),"volleyvision":volleyvision(args,out)}
    (out/"rapport05.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(out)


if __name__=="__main__":
    main()
