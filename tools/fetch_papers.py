import subprocess, os, hashlib, json, sys

papers = [
 # q1
 ("q1","blockcv_2019.pdf","https://www.biorxiv.org/content/biorxiv/early/2018/06/28/357798.full.pdf"),
 ("q1","spatial_cv_cnn_2022.pdf","https://publikationen.bibliothek.kit.edu/1000156879/150437966"),
 ("q1","qadi_2022.pdf","https://www.mdpi.com/1424-8220/22/12/4506/pdf"),
 ("q1","flood_unet_s1_2024.pdf","https://ieeexplore.ieee.org/ielx7/4609443/4609444/10496822.pdf"),
 # q2
 ("q2","film_2018.pdf","https://arxiv.org/pdf/1709.07871"),
 ("q2","sgma_2026.pdf","https://arxiv.org/pdf/2603.02505"),
 ("q2","moe_missing_modality_2025.pdf","https://arxiv.org/pdf/2511.11460"),
 ("q2","tle_fedformer_2026.pdf","https://www.mdpi.com/2072-4292/18/6/895/pdf"),
 # q3
 ("q3","hand_nwm_2019.pdf","https://nhess.copernicus.org/articles/19/2405/2019/nhess-19-2405-2019.pdf"),
 ("q3","hand_datascarce_2024.pdf","https://link.springer.com/content/pdf/10.1007/s12145-023-01218-x.pdf"),
 ("q3","dl_flood_review_2022.pdf","https://hess.copernicus.org/articles/26/4345/2022/hess-26-4345-2022.pdf"),
 ("q3","floweo_2025.pdf","https://arxiv.org/pdf/2512.05140"),
 # q4
 ("q4","mcdm_flood_survey_2016.pdf","https://nhess.copernicus.org/articles/16/1019/2016/nhess-16-1019-2016.pdf"),
 ("q4","rough_ahp_flood_2017.pdf","https://www.mdpi.com/2073-4441/9/6/360/pdf"),
 ("q4","game_weight_flood_2026.pdf","https://www.mdpi.com/2072-4292/18/16/2668/pdf"),
 ("q4","isolated_communities_2026.pdf","https://www.frontiersin.org/journals/built-environment/articles/10.3389/fbuil.2026.1856100/pdf"),
 ("q4","vikor_review_2016.pdf","https://www.mdpi.com/2071-1050/8/1/37/pdf"),
]
ua = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
rows=[]
for d,name,url in papers:
    path = f"papers/{d}/{name}"
    if os.path.exists(path) and open(path,'rb').read(5)==b'%PDF-':
        rows.append((d,name,os.path.getsize(path),"cached")); continue
    r = subprocess.run(["curl","-sSL","--max-time","90","-A",ua,"-o",path,url], capture_output=True, text=True)
    ok = os.path.exists(path) and open(path,'rb').read(5)==b'%PDF-'
    size = os.path.getsize(path) if os.path.exists(path) else 0
    if not ok and os.path.exists(path): os.remove(path)
    rows.append((d,name,size,"ok" if ok else f"FAIL {r.returncode}"))
for r in rows: print("%-3s %-38s %9d %s"%r)
print("downloaded", sum(1 for r in rows if r[3] in ("ok","cached")), "/", len(rows))
