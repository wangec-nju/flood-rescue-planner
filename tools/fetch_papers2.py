import subprocess, os
papers = [
 ("q1","qadi_2022.pdf","https://edoc.hu-berlin.de/bitstreams/a685508a-ec7e-45b0-ad98-274cb1317cd7/download"),
 ("q1","resampling_methods_2018.pdf","https://unsworks.unsw.edu.au/bitstreams/64c422f4-8ea9-4784-8f15-e9e00662487a/download"),
 ("q2","flora_2026.pdf","https://arxiv.org/pdf/2605.02137"),
 ("q3","hand_nwm_2019.pdf","https://nhess.copernicus.org/articles/19/2405/2019/nhess-19-2405-2019.pdf"),
 ("q4","fuzzy_vikor_2015.pdf","https://nhess.copernicus.org/articles/15/863/2015/nhess-15-863-2015.pdf"),
 ("q4","vietnam_topsis_2019.pdf","https://unsworks.unsw.edu.au/bitstreams/908858be-079b-4356-ad21-27af94512f77/download"),
 ("q4","critical_facility_2022.pdf","https://udspace.udel.edu/bitstreams/40a40f0a-baf4-4bc1-ba85-558c2b0df750/download"),
 ("q4","road_network_failure_2026.pdf","https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0354204&type=printable"),
 ("q4","ahp_geosi_2021.pdf","https://jurnal.unej.ac.id/index.php/GEOSI/article/download/21668/10593"),
 ("q4","entropy_vikor_2024.pdf","https://dergipark.org.tr/en/download/article-file/3079015"),
]
ua="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36"
for d,name,url in papers:
    path=f"papers/{d}/{name}"
    r=subprocess.run(["curl","-sSL","--max-time","120","-A",ua,"-o",path,url],capture_output=True)
    ok=os.path.exists(path) and open(path,'rb').read(5)==b'%PDF-'
    size=os.path.getsize(path) if os.path.exists(path) else 0
    if not ok and os.path.exists(path): os.remove(path)
    print(f"{d} {name:38s} {size:9d} {'ok' if ok else 'FAIL'}")
