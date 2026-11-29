import glob, os, re, json
from pypdf import PdfReader
os.makedirs("papers/txt", exist_ok=True)
manifest=[]
for d in ["q1","q2","q3","q4"]:
    for p in sorted(glob.glob(f"papers/{d}/*.pdf")):
        name=os.path.basename(p)[:-4]
        out=f"papers/txt/{d}__{name}.txt"
        try:
            r=PdfReader(p)
            n=len(r.pages)
            text="\n\n".join((pg.extract_text() or "") for pg in r.pages)
            if len(text.strip())<500: raise RuntimeError("no text layer")
            open(out,"w",encoding="utf-8").write(text)
            first=" ".join(text[:400].split())
            manifest.append({"dir":d,"file":os.path.basename(p),"pages":n,"chars":len(text),"txt":out,"head":first[:180]})
            print(f"{d} {name:36s} pages={n:3d} chars={len(text):7d} OK")
        except Exception as e:
            print(f"{d} {name:36s} FAIL {e}")
json.dump(manifest,open("papers/manifest.json","w"),ensure_ascii=False,indent=1)
