import subprocess, os
papers=[
 ("q4","game_weight_2026.pdf","https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-02668/article_deploy/remotesensing-18-02668.pdf"),
 ("q4","ahp_flood_2017.pdf","https://mdpi-res.com/d_attachment/water/water-09-00360/article_deploy/water-09-00360.pdf"),
 ("q4","entropy_topsis_flood_2023.pdf","https://mdpi-res.com/d_attachment/sustainability/sustainability-15-16061/article_deploy/sustainability-15-16061.pdf"),
 ("q2","tle_fedformer_2026.pdf","https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00895/article_deploy/remotesensing-18-00895.pdf"),
]
for d,n,u in papers:
    p=f"papers/{d}/{n}"
    subprocess.run(["curl","-sSL","--max-time","90","-A","Mozilla/5.0","-o",p,u],capture_output=True)
    ok=os.path.exists(p) and open(p,'rb').read(5)==b'%PDF-'
    print(d,n,os.path.getsize(p) if os.path.exists(p) else 0,"ok" if ok else "FAIL")
