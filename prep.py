import json, os, re, hashlib, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from runcheck import check_parallel

W = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(W, "raw.jsonl")

def strip_comments(js):
    out, i, n = [], 0, len(js)
    while i < n:
        c = js[i]
        if c in "\"'`":
            q = c; j = i + 1
            while j < n and js[j] != q:
                j += 2 if js[j] == "\\" else 1
            out.append(js[i:j + 1]); i = j + 1
        elif js.startswith("//", i):
            j = js.find("\n", i); i = n if j < 0 else j
        elif js.startswith("/*", i):
            j = js.find("*/", i + 2); i = n if j < 0 else j + 2
        else:
            out.append(c); i += 1
    s = "".join(out)
    lines = [l.rstrip() for l in s.replace("\t", "  ").split("\n")]
    s = "\n".join(lines)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s

def lead_comment(js):
    m = re.match(r"\s*(/\*[\s\S]*?\*/|(?:\s*//[^\n]*\n)+)", js)
    if not m:
        return ""
    t = re.sub(r"^\s*(/\*+|\*+/|\*|//)", "", m.group(1), flags=re.M)
    t = re.sub(r"https?://\S+|@\w+|\S+@\S+", "", t)
    t = " ".join(t.split())
    bad = re.compile(r"copyright|licen[cs]e|youtube|video|patreon|twitter|github|author|daniel shiffman|coding train|code for|part \d", re.I)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip() and not bad.search(s)]
    t = " ".join(sents)[:220]
    return t if len(t) > 12 else ""

def title_from(path, repo):
    parts = [p for p in re.split(r"[\\/]", path) if p and p not in (".", "sketch.js", "src", "js", "sketches", "examples", "docs", "public", "P5", "p5")]
    cand = parts[-1] if parts else repo.split("/")[-1]
    cand = re.sub(r"\.js$", "", cand)
    if cand.lower() in ("sketch", "index", "main", "script", "app"):
        cand = parts[-2] if len(parts) > 1 else repo.split("/")[-1]
    cand = re.sub(r"^[\d._-]+", "", cand)
    cand = re.sub(r"([a-z])([A-Z])", r"\1 \2", cand)
    cand = re.sub(r"[_\-.]+", " ", cand).strip()
    return cand

STARTS = ["Make", "Create", "Write a p5.js sketch of", "Code", "Build", "I want", "Can you make", "Generate", "make", "p5.js:"]

def make_prompts(r, rng):
    t = title_from(r["path"], r["repo"])
    lc = lead_comment(r["raw"])
    desc = " ".join((r["desc"] or "").split())[:200]
    desc = re.sub(r"https?://\S+", "", desc)
    ps = []
    if t and len(t) > 2:
        ps.append(f"{rng.choice(STARTS)} {t.lower() if rng.random() < 0.5 else t}")
    if lc:
        ps.append(f"{rng.choice(STARTS)} a sketch: {lc}" if rng.random() < 0.5 else lc)
    if t and lc:
        ps.append(f"{t}. {lc}")
    if desc and len(desc) > 10 and t:
        ps.append(f"{t}: {desc}")
    return list(dict.fromkeys(p for p in ps if 5 < len(p) < 300))

def main():
    rows = [json.loads(l) for l in open(RAW)]
    print("raw", len(rows))
    seen, uniq = set(), []
    OKL = {"MIT", "Apache-2.0", "CC0-1.0", "Unlicense", "BSD-3-Clause", "ISC", "BSD-2-Clause", "0BSD", "WTFPL", "Zlib"}
    for r in rows:
        if r.get("license") not in OKL:
            continue
        code = strip_comments(r["code"])
        if not (200 <= len(code) <= 9000) or "function setup" not in code or "createCanvas" not in code:
            continue
        if re.search(r"\bWEBGL\b|noCanvas\(|\b(ml5|firebase|THREE|Tone|Matter|io|tf|dat|Hammer|p5grain|RiveScript|faceapi|handpose|socket)\s*\.|load(Image|Sound|Font|JSON|Strings|Model|Table|XML|Bytes|Shader)\s*\(|createCapture|createVideo|createAudio|select\(\s*['\"]#|getElementById", code):
            continue
        norm = re.sub(r"\s+", "", code)
        h = hashlib.sha1(norm.encode()).hexdigest()
        h2 = hashlib.sha1(norm[:600].encode()).hexdigest()
        if h in seen or h2 in seen:
            continue
        seen.add(h); seen.add(h2)
        r["raw"] = r["code"]; r["code"] = code; r["id"] = h[:16]
        uniq.append(r)
    print("dedup", len(uniq))
    res = check_parallel(uniq, workers=4, size=12)
    good = [r for r in uniq if res.get(r["id"], {}).get("ok")]
    print("pass check", len(good))
    rng = random.Random(0)
    out = []
    for r in good:
        ps = make_prompts(r, rng)
        if not ps:
            continue
        out.append({"id": r["id"], "repo": r["repo"], "license": r["license"], "path": r["path"], "prompts": ps,
                    "code": r["code"], "moves": res[r["id"]].get("moves", False)})
    rng.shuffle(out)
    nval = max(50, len(out) // 40)
    with open(os.path.join(W, "train.jsonl"), "w") as f:
        for r in out[nval:]:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(W, "val.jsonl"), "w") as f:
        for r in out[:nval]:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(W, "checks_all.jsonl"), "w") as f:
        for k, v in res.items():
            f.write(json.dumps(v) + "\n")
    print("pairs", sum(len(r["prompts"]) for r in out), "sketches", len(out), "val", nval)

main()
