"""Download and clean the training corpus from Arabic Wikisource."""
import json, re, urllib.parse, urllib.request, os

API = "https://ar.wikisource.org/w/api.php"
UA = {"User-Agent": "corpus-fetch/1.0 (research; contact: none)"}

def get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))

def wikitext(titles):
    out = {}
    for i in range(0, len(titles), 20):
        chunk = titles[i:i+20]
        d = get({"action":"query","format":"json","prop":"revisions","rvslots":"main",
                 "rvprop":"content|timestamp","titles":"|".join(chunk)})
        for p in d["query"]["pages"].values():
            rev = p["revisions"][0]
            out[p["title"]] = rev["slots"]["main"]["*"]
    return out

def list_subpages(prefix, limit=500):
    d = get({"action":"query","format":"json","list":"allpages","apprefix":prefix,"aplimit":str(limit)})
    return [p["title"] for p in d["query"]["allpages"]]

def strip_templates(s):
    # remove nested {{...}} templates
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    return s

def clean(s):
    s = s.replace("\u200f", "").replace("\u200e", "")
    s = re.sub(r"<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    s = re.sub(r"<ref[^>]*/>", "", s)
    s = strip_templates(s)
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"\[https?://[^\]]*\]", "", s)
    s = re.sub(r"'''?", "", s)
    s = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", s, flags=re.M)
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("&nbsp;", " ")
    lines = []
    for ln in s.split("\n"):
        ln = ln.strip()
        if not ln:
            lines.append("")
            continue
        if ln.startswith(("|", "!", "{{", "}}", "[[", "تصنيف:", "Category:")):
            continue
        if len(ln) < 2:
            continue
        if "|" in ln or ln.startswith("<"):
            continue
        if re.match(r"^-{2,}", ln) or ">>" in ln or "<<" in ln:
            continue
        if re.match(r"^الجزء (الأول|الثاني|الثالث|الرابع|الأخير)$", ln):
            continue
        if re.fullmatch(r"[\d\s.,،-]+", ln):
            continue
        lines.append(ln)
    s = "\n".join(lines)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

titles = []
for v in ["الجزء الأول", "الجزء الثاني", "الجزء الثالث", "الجزء الرابع"]:
    titles.append("ألف ليلة وليلة/" + v)
titles += list_subpages("كليلة ودمنة/")
print("pages:", len(titles))

texts = wikitext(titles)
parts = []
for t in titles:
    raw = texts.get(t)
    if not raw:
        print("MISSING", t); continue
    c = clean(raw)
    parts.append(c)
    print(f"{t}: raw {len(raw)} -> clean {len(c)}")

raw_all = "\n\n".join(parts)
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "corpus.txt")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write(raw_all)
print("total clean chars:", len(raw_all), "words:", len(raw_all.split()))
