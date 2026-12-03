import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E
from runcheck import check_parallel

W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(W, "rs")
os.makedirs(OUT, exist_ok=True)
N = int(os.environ.get("N", 8))
TEMP = float(os.environ.get("TEMP", 0.5))
CH = 25

def main():
    m, tok, ck = E.load_model()
    rows = [json.loads(l) for l in open(os.path.join(W, "train.jsonl"))]
    for c0 in range(0, len(rows), CH):
        fp = os.path.join(OUT, f"chunk{c0:05d}.jsonl")
        if os.path.exists(fp):
            continue
        part = rows[c0:c0 + CH]
        prompts = [r["prompts"][0] for r in part]
        t0 = time.time()
        gens = E.generate(m, tok, prompts, n=N, temp=TEMP, seed=c0)
        cand = []
        for i, g in enumerate(gens):
            for si, code in enumerate(dict.fromkeys(g)):
                if len(code) > 80:
                    cand.append({"id": f"{c0+i}_{si}", "i": c0 + i, "prompt": prompts[i], "code": code})
        res = check_parallel(cand, workers=4, size=12)
        best = {}
        for c in cand:
            r = res.get(c["id"], {})
            if not r.get("ok"):
                continue
            score = (1 if r.get("moves") else 0, len(c["code"]))
            if c["i"] not in best or score > best[c["i"]][0]:
                best[c["i"]] = (score, c)
        with open(fp + ".tmp", "w") as f:
            for _, c in best.values():
                f.write(json.dumps({"prompts": [c["prompt"]], "code": c["code"], "license": "self-generated", "src_i": c["i"]}) + "\n")
        os.rename(fp + ".tmp", fp)
        print(f"chunk {c0} kept {len(best)}/{len(part)} of {len(cand)} cands {(time.time()-t0)/60:.1f} min", flush=True)
    print("RS_DONE", flush=True)

main()
