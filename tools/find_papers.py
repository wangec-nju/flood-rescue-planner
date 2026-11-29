import json, sys, urllib.parse, urllib.request

def search(q, n=8):
    url = ("https://api.openalex.org/works?filter=title_and_abstract.search:" + urllib.parse.quote(q)
           + ",is_oa:true&per-page=%d&sort=relevance_score:desc" % n
           + "&select=id,title,publication_year,doi,cited_by_count,primary_location,locations")
    req = urllib.request.Request(url, headers={"User-Agent": "research-agent/1.0 (mailto:research@example.org)"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)["results"]

def pdfs(w):
    out = []
    if w.get("primary_location") and w["primary_location"].get("pdf_url"):
        out.append(w["primary_location"]["pdf_url"])
    for loc in (w.get("locations") or []):
        if loc.get("pdf_url"): out.append(loc["pdf_url"])
    return list(dict.fromkeys(out))

for q in sys.argv[1:]:
    print("="*100); print("QUERY:", q)
    try:
        for w in search(q):
            print(f"- {w['title']} ({w['publication_year']}) cited={w['cited_by_count']}")
            print(f"    doi={w.get('doi')}")
            for u in pdfs(w)[:2]: print("    PDF:", u)
    except Exception as e:
        print("ERROR", e)
