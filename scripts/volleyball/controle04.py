"""Contrôle visuel hors ligne des projections du test 03, sans recalage."""
import base64
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "kinetix-experiments/volleyball"


def encode(image):
    if image is None or image.shape[:2] != (1080, 1920):
        raise ValueError("Image 1920 × 1080 requise")
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise OSError("Encodage JPEG impossible")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def generate(root):
    folder = root / "calibration"
    records = json.loads((folder / "test03/hypotheses.json").read_text())
    views = []
    for record in records:
        source = Path(record["source"]).name
        name = source.split("_")[0]
        if not name.isalnum():
            raise ValueError(name)
        if record["statut"] != "hypothese":
            print(name, "sans projection, contrôle impossible")
            continue
        matrix = np.asarray(record["image_vers_metres"], float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
            raise ValueError(name)
        images = {"Fond médian": encode(cv2.imread(str(folder / "test02" / source)))}
        video = root / "datasets/volliq" / name / f"{name}.mp4"
        if video.is_file():
            cap = cv2.VideoCapture(str(video))
            try:
                for index in (135, 405, 765):
                    if cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                        ok, frame = cap.read()
                        if ok:
                            images[f"Image {index}"] = encode(frame)
            finally:
                cap.release()
        print(name, list(images))
        views.append(dict(name=name, matrix=matrix.tolist(), images=images))
    if not views:
        raise ValueError("Aucune projection disponible")
    out = folder / "test04/controle.html"
    out.parent.mkdir(exist_ok=True)
    data = json.dumps(views, allow_nan=False).replace("<", r"\u003c")
    out.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(out)


PAGE = """<!doctype html><html lang="fr"><meta charset="utf-8">
<title>Kinetix · Contrôle du terrain</title>
<style>
*{box-sizing:border-box}body{margin:2vh 3vw;background:#eff4f2;color:#123831;font:16px system-ui}
header,nav,main{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:22px;margin-right:auto}button,select{font:inherit;padding:9px;border:1px solid #aac2ba;border-radius:7px;background:white;color:inherit;cursor:pointer}
.active,#save{background:#08664f;color:white}main{align-items:flex-start;margin:14px 0}
aside{width:255px;background:white;padding:13px;border-radius:10px}
section{flex:1;min-width:500px}canvas{width:100%;display:block;cursor:crosshair;border-radius:8px}
#map{display:grid;grid-template-columns:40px 1fr 40px;align-items:center;gap:11px 2px;text-align:center;background:#e6f4ee;padding:10px 5px;margin:12px 0;font-size:14px}
#map button{padding:7px 0}#map .active{background:#f9c147;color:#192f27}
#target{display:block;margin-bottom:10px}p{line-height:1.45}table{width:100%;text-align:left}
td,th{padding:7px;border-bottom:1px solid #c5d5cf}#report{background:white;padding:16px}
</style>
<header><h1>Kinetix / Volley · Contrôle 04</h1><nav id="tabs"></nav>
<button id="show">Voir les écarts</button><button id="save">Exporter le JSON</button></header>
<main><aside><b>Fond éloigné</b><div id="map"></div><b>Fond proche</b>
<p>G et D désignent les deux côtés vus depuis le fond proche. Suis chaque ligne de côté jusqu’au fond éloigné.</p>
<div id="count"></div></aside>
<section><b id="target"></b><nav><select id="frame"></select><button id="skip">Masqué / incertain</button>
<button id="undo">Annuler</button><span id="zoom">Clic pour placer · molette pour zoomer</span></nav>
<p>Clique au centre du croisement des lignes foncées au sol. Pour le milieu, vise la ligne sous le filet. Évite les poteaux.</p>
<canvas id="photo" width="1920" height="1080"></canvas></section></main>
<div id="report" hidden></div>
<script>
const views=__DATA__, $=id=>document.getElementById(id), c=$('photo'), ctx=c.getContext('2d')
const labels=['Fond éloigné','Attaque éloignée','Milieu','Attaque proche','Fond proche']
const points=[18,12,9,6,0].flatMap((y,i)=>[0,9].map(x=>({x,y,label:labels[i]+(x?' · D':' · G')})))
let v=0,i=8,k=1,ox=0,oy=0,img,history04=[]
const order=[8,9,6,7,4,5,2,3,0,1]
views.forEach(a=>a.clicks=Array(10).fill(null))
function button(parent,text,action,active){
 const b=document.createElement('button');b.textContent=text;b.onclick=action
 if(active)b.className='active';$(parent).append(b)
}
function ui(){
 $('tabs').replaceChildren();$('map').replaceChildren()
 views.forEach((a,j)=>button('tabs',a.name,()=>select(j),v===j))
 points.forEach((p,j)=>{
  const t=views[v].clicks[j]
  button('map',t?(t.skip?'—':'✓'):(j%2?'D':'G'),()=>{i=j;ui()},i===j)
  if(j%2===0){let s=document.createElement('span');s.textContent=labels[j/2];$('map').append(s)}
 })
 $('count').textContent=views[v].clicks.filter(t=>t&&!t.skip).length+' / 10 placés'
 $('target').textContent=i<0?'Vue terminée. Choisis une autre caméra ou consulte les écarts.':points[i].label
 $('report').hidden=true
 draw()
}
function select(j){
 v=j;i=order.find(n=>!views[v].clicks[n])??-1;k=1;ox=oy=0
 $('frame').replaceChildren(...Object.keys(views[v].images).map(s=>new Option(s,s)))
 loadFrame();ui()
}
function loadFrame(){
 img=new Image();img.onload=draw;img.src=views[v].images[$('frame').value]
}
$('frame').onchange=loadFrame
function draw(){
 ctx.setTransform(k,0,0,k,-ox*k,-oy*k)
 ctx.clearRect(ox,oy,c.width/k,c.height/k)
 if(!img.complete||!img.naturalWidth)return
 ctx.drawImage(img,0,0)
 views[v].clicks.forEach(t=>{
  if(!t||t.skip)return
  ctx.beginPath();ctx.arc(t.u,t.w,9/k,0,Math.PI*2)
  ctx.strokeStyle='#132937';ctx.lineWidth=6/k;ctx.stroke()
  ctx.strokeStyle='#ffd44a';ctx.lineWidth=3/k;ctx.stroke()
 })
}
function pos(e){
 const r=c.getBoundingClientRect()
 return [ox+(e.clientX-r.left)*1920/r.width/k,oy+(e.clientY-r.top)*1080/r.height/k]
}
c.onwheel=e=>{
 e.preventDefault();const [x,y]=pos(e),old=k
 k=Math.min(8,Math.max(1,k*(e.deltaY<0?1.5:1/1.5)))
 ox=Math.min(1920-1920/k,Math.max(0,x-(x-ox)*old/k))
 oy=Math.min(1080-1080/k,Math.max(0,y-(y-oy)*old/k));draw()
}
function put(t){
 if(i<0)return
 history04.push([v,i,views[v].clicks[i]])
 views[v].clicks[i]=t;i=order.find(n=>!views[v].clicks[n])??-1;ui()
}
c.onclick=e=>{
 if(!img.complete||!img.naturalWidth)return
 const [u,w]=pos(e);put({u,w,frame:$('frame').value})
}
$('skip').onclick=()=>put({skip:true})
$('undo').onclick=()=>{
 if(!history04.length)return
 const [j,n,t]=history04.pop();views[j].clicks[n]=t;select(j);i=n;ui()
}
function measure(a){
 const rows=points.map((p,j)=>{
  const t=a.clicks[j]
  if(!t||t.skip)return {...p,status:t?'incertain':'à placer'}
  const [x,y,z]=a.matrix.map(([b,d,f])=>b*t.u+d*t.w+f)
  if(Math.abs(z)<1e-10)return {...p,...t,status:'projection impossible'}
  return {...p,...t,cm:100*Math.hypot(x/z-p.x,y/z-p.y)}
 })
 const errors=rows.filter(r=>Number.isFinite(r.cm)).map(r=>r.cm)
 return {name:a.name,matrix:a.matrix,rows,n:errors.length,
 mean_cm:errors.length?errors.reduce((a,b)=>a+b)/errors.length:null,
 max_cm:errors.length?Math.max(...errors):null}
}
const fmt=x=>x==null?'—':x.toFixed(1)+' cm'
$('show').onclick=()=>{
 const data=views.map(measure)
 $('report').innerHTML='<b>Écarts au sol · cible moyenne de 25 cm</b><p>Les points ignorés sont exclus. Une moyenne partielle ne valide pas toute la vue.</p><table>'+
 '<tr><th>Repère</th>'+data.map(a=>'<th>'+a.name+' · '+a.n+'/10</th>').join('')+'</tr>'+
 points.map((p,j)=>'<tr><td>'+p.label+'</td>'+data.map(a=>'<td>'+(a.rows[j].status||fmt(a.rows[j].cm))+'</td>').join('')+'</tr>').join('')+
 ['mean_cm','max_cm'].map((key,j)=>'<tr><th>'+['Moyenne','Maximum'][j]+'</th>'+data.map(a=>'<th>'+fmt(a[key])+'</th>').join('')+'</tr>').join('')+'</table>'
 $('report').hidden=false;$('report').scrollIntoView()
}
$('save').onclick=()=>{
 const link=document.createElement('a')
 link.href=URL.createObjectURL(new Blob([JSON.stringify(views.map(measure),null,2)],{type:'application/json'}))
 link.download='controle04.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
select(0)
</script></html>"""


if __name__ == "__main__":
    generate(ROOT)
