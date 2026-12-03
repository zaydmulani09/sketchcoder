import json, os, re, subprocess, sys, time, hashlib, shutil
from concurrent.futures import ThreadPoolExecutor

W = os.path.dirname(os.path.abspath(__file__))
CL = os.path.join(W, "clones")
os.makedirs(CL, exist_ok=True)
REPOS = os.path.join(W, "repos.jsonl")
RAW = os.path.join(W, "raw.jsonl")

LICS = ["mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "unlicense", "cc0-1.0", "isc", "0bsd", "zlib", "wtfpl"]
TOPICS = ["p5js", "p5", "p5-js", "creative-coding", "generative-art", "p5js-sketches", "p5js-game", "coding-challenges"]
STARS = ["0", "1", "2..3", "4..8", "9..30", ">30"]

def gh_search(q, page):
    r = subprocess.run(["gh", "api", "-X", "GET", "search/repositories", "-f", f"q={q}", "-f", "per_page=100", "-f", f"page={page}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr[:200]
    return json.loads(r.stdout), ""

def find_repos():
    seen = {}
    if os.path.exists(REPOS):
        for l in open(REPOS):
            d = json.loads(l); seen[d["full_name"]] = d
    qs = []
    for t in TOPICS:
        for lic in LICS:
            qs.append(f"topic:{t} license:{lic}")
    for lic in ["mit", "apache-2.0", "unlicense", "cc0-1.0", "bsd-3-clause", "isc"]:
        for s in STARS:
            qs.append(f"p5.js in:name,description,readme license:{lic} stars:{s}")
            qs.append(f"p5js sketch in:name,description license:{lic} stars:{s}")
    for s in STARS:
        qs.append(f"topic:p5js license:mit stars:{s}")
    f = open(REPOS, "a")
    for q in qs:
        for page in range(1, 11):
            d, e = gh_search(q, page)
            if d is None:
                if "rate limit" in e.lower() or "403" in e:
                    time.sleep(60); d, e = gh_search(q, page)
                if d is None:
                    print("ERR", q, e, flush=True); break
            items = d.get("items", [])
            for it in items:
                fn = it["full_name"]
                if fn in seen or it.get("fork") or it.get("size", 0) > 150000:
                    continue
                lic = (it.get("license") or {}).get("spdx_id")
                rec = {"full_name": fn, "license": lic, "desc": it.get("description") or "", "branch": it.get("default_branch"), "size": it.get("size", 0)}
                seen[fn] = rec; f.write(json.dumps(rec) + "\n"); f.flush()
            time.sleep(2.2)
            if len(items) < 100:
                break
        print(q, len(seen), flush=True)
    f.close()
    return list(seen.values())

SRC = re.compile(r"<script[^>]*\bsrc\s*=\s*[\"']([^\"']+)[\"']", re.I)
LIBS = re.compile(r"(^|/)(p5|p5\.min|p5\.sound|p5\.sound\.min|p5\.dom|p5\.dom\.min|addons/.*)\.js$|cdn|https?://", re.I)

def read(p):
    try:
        with open(p, encoding="utf8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""

def extract(repo, root):
    out = []
    used = set()
    for dp, dn, fns in os.walk(root):
        if "node_modules" in dp or "/." in dp or "/libraries" in dp or "/lib" in dp.lower().split(root.lower())[-1]:
            continue
        for fn in fns:
            if fn.lower() != "index.html":
                continue
            html = read(os.path.join(dp, fn))
            if "p5" not in html:
                continue
            srcs = SRC.findall(html)
            local = [s for s in srcs if not LIBS.search(s)]
            if not local or len(local) > 8:
                continue
            parts, ok = [], True
            for s in local:
                p = os.path.normpath(os.path.join(dp, s.split("?")[0]))
                if not p.startswith(root) or not os.path.exists(p) or os.path.getsize(p) > 40000:
                    ok = False; break
                parts.append(read(p)); used.add(p)
            if not ok:
                continue
            code = "\n\n".join(parts)
            if "function setup" not in code:
                continue
            out.append({"repo": repo["full_name"], "license": repo["license"], "desc": repo["desc"],
                        "path": os.path.relpath(dp, root), "code": code})
    for dp, dn, fns in os.walk(root):
        if "node_modules" in dp or "/." in dp:
            continue
        for fn in fns:
            p = os.path.join(dp, fn)
            if fn.endswith(".js") and p not in used and fn not in ("p5.js", "p5.min.js") and os.path.getsize(p) < 20000:
                code = read(p)
                if "function setup" in code and "createCanvas" in code:
                    out.append({"repo": repo["full_name"], "license": repo["license"], "desc": repo["desc"],
                                "path": os.path.relpath(p, root), "code": code})
    return out

def clone(repo):
    name = repo["full_name"].replace("/", "__")
    dst = os.path.join(CL, name)
    if not os.path.exists(dst):
        try:
            subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:limit=60k", "--no-tags",
                            f"https://github.com/{repo['full_name']}", dst], timeout=120, capture_output=True,
                           env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        except Exception:
            pass
    try:
        rows = extract(repo, dst) if os.path.isdir(dst) else []
    except Exception:
        rows = []
    shutil.rmtree(dst, ignore_errors=True)
    return rows

def main():
    repos = find_repos() if "--skip-search" not in sys.argv else [json.loads(l) for l in open(REPOS)]
    done = set()
    if os.path.exists(os.path.join(W, "done_repos.txt")):
        done |= set(open(os.path.join(W, "done_repos.txt")).read().split())
    if os.path.exists(RAW):
        for l in open(RAW):
            done.add(json.loads(l)["repo"])
    repos = [r for r in repos if r["full_name"] not in done]
    print("to clone", len(repos), flush=True)
    n = 0
    with open(RAW, "a") as f, ThreadPoolExecutor(12) as ex:
        for rows in ex.map(clone, repos):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            n += 1
            if n % 50 == 0:
                f.flush(); print("cloned", n, flush=True)
    print("COLLECT_DONE", flush=True)

main()
