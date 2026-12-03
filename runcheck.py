import json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

W = os.path.dirname(os.path.abspath(__file__))
NODE_CHECK = os.path.join(W, "js", "check.js")

def run_batch(rows, timeout):
    with tempfile.TemporaryDirectory() as td:
        i, o = os.path.join(td, "i.jsonl"), os.path.join(td, "o.jsonl")
        with open(i, "w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "code": r["code"]}) + "\n")
        try:
            subprocess.run(["node", "--max-old-space-size=1024", NODE_CHECK, i, o], timeout=timeout, capture_output=True, cwd=td)
        except subprocess.TimeoutExpired:
            pass
        got = {}
        if os.path.exists(o):
            for l in open(o):
                try:
                    d = json.loads(l); got[d["id"]] = d
                except Exception:
                    pass
        return got

def check_rows(rows, size=12):
    out = {}
    pending = list(rows)
    while pending:
        b, pending = pending[:size], pending[size:]
        got = run_batch(b, timeout=3 + 4 * len(b))
        out.update(got)
        miss = [r for r in b if r["id"] not in got]
        if miss and len(b) > 1:
            hang = miss[0]
            out[hang["id"]] = {"id": hang["id"], "ok": False, "err": "hang", "nonblank": False, "moves": False}
            pending = miss[1:] + pending
        elif miss:
            out[miss[0]["id"]] = {"id": miss[0]["id"], "ok": False, "err": "hang", "nonblank": False, "moves": False}
    return out

def check_parallel(rows, workers=4, size=12):
    chunks = [rows[i::workers] for i in range(workers)]
    res = {}
    with ThreadPoolExecutor(workers) as ex:
        for d in ex.map(lambda c: check_rows(c, size), chunks):
            res.update(d)
    return res

if __name__ == "__main__":
    inp, out = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(inp)]
    res = check_parallel(rows, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(res.get(r["id"], {"id": r["id"], "ok": False, "err": "missing"})) + "\n")
    print("ok", sum(1 for v in res.values() if v.get("ok")), "of", len(rows))
