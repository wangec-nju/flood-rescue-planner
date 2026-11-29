import subprocess, os
papers = [
 ("q1","sar_preprocess_eval_2025.pdf","https://arxiv.org/pdf/2510.11305"),
 ("q1","urban_sar_floods_2024.pdf","https://arxiv.org/pdf/2406.04111"),
 ("q2","misalignment_crosssensor_2026.pdf","https://arxiv.org/pdf/2606.30511"),
 ("q2","vvvh_fusion_2026.pdf","https://arxiv.org/pdf/2605.02153"),
 ("q3","s1s2_exposure_2023.pdf","https://arxiv.org/pdf/2306.06074"),
]
ua="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36"
for d,name,url in papers:
    path=f"papers/{d}/{name}"
    subprocess.run(["curl","-sSL","--max-time","120","-A",ua,"-o",path,url],capture_output=True)
    ok=os.path.exists(path) and open(path,'rb').read(5)==b'%PDF-'
    size=os.path.getsize(path) if os.path.exists(path) else 0
    if not ok and os.path.exists(path): os.remove(path)
    print(f"{d} {name:38s} {size:9d} {'ok' if ok else 'FAIL'}")
