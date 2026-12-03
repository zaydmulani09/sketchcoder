import json, os, sys, time, random
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CTX", "1024")
import train as T
from tokenizers import Tokenizer
from runcheck import check_parallel

W = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(4)

def load_model():
    ck = torch.load(os.path.join(W, "model", os.environ.get("MODEL", "best.pt")), map_location="cpu")
    c = ck["cfg"]
    T.D, T.L, T.H, T.CTX = c["D"], c["L"], c["H"], c["CTX"]
    m = T.GPT(c["V"]); m.load_state_dict(ck["model"]); m.eval()
    tok = Tokenizer.from_file(os.path.join(W, "model", "tokenizer.json"))
    return m, tok, ck

def step_cache(m, idx, cache, pos):
    x = m.tok(idx) + m.pos(torch.arange(pos, pos + idx.shape[1]))
    new = []
    for bi, b in enumerate(m.blocks):
        B, Tn, C = x.shape
        q, k, v = b.qkv(b.ln1(x)).split(C, 2)
        q, k, v = [t.view(B, Tn, T.H, C // T.H).transpose(1, 2) for t in (q, k, v)]
        if cache is not None:
            k = torch.cat([cache[bi][0], k], 2); v = torch.cat([cache[bi][1], v], 2)
        new.append((k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + b.proj(y.transpose(1, 2).reshape(B, Tn, C))
        x = x + b.ff(b.ln2(x))
    return m.head(m.ln(x))[:, -1, :], new

@torch.no_grad()
def generate(m, tok, prompts, n=1, temp=0.8, topk=40, max_new=900, seed=0):
    torch.manual_seed(seed)
    e_id = tok.token_to_id("<|e|>")
    out = []
    for p in prompts:
        ids = tok.encode("<|p|>" + p.strip() + "<|c|>").ids
        x = torch.tensor([ids] * n)
        lg, cache = step_cache(m, x, None, 0)
        gen = [[] for _ in range(n)]
        done = torch.zeros(n, dtype=torch.bool)
        pos = len(ids)
        for _ in range(max_new):
            if pos >= T.CTX:
                break
            lg = lg / temp
            v, _ = torch.topk(lg, topk)
            lg[lg < v[:, [-1]]] = -1e9
            nx = torch.multinomial(F.softmax(lg, -1), 1)
            for j in range(n):
                if not done[j]:
                    gen[j].append(nx[j, 0].item())
            done |= nx[:, 0] == e_id
            if done.all():
                break
            lg, cache = step_cache(m, nx, cache, pos)
            pos += 1
        res = []
        for g in gen:
            if e_id in g:
                g = g[:g.index(e_id)]
            res.append(tok.decode(g).strip())
        out.append(res)
    return out

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    tag = sys.argv[2] if len(sys.argv) > 2 else "tuned"
    m, tok, ck = load_model()
    ev = [json.loads(l) for l in open(os.path.join(W, "eval_prompts.jsonl"))][:int(os.environ.get("NEVAL", 200))]
    t0 = time.time()
    gens = generate(m, tok, [r["prompt"] for r in ev], n=n, temp=float(os.environ.get("TEMP", 0.8)))
    rows = []
    for i, (r, g) in enumerate(zip(ev, gens)):
        for si, code in enumerate(g):
            rows.append({"id": f"{i}_{si}", "i": i, "si": si, "prompt": r["prompt"], "held_out": r["held_out"], "code": code})
    print(f"gen {len(rows)} in {(time.time()-t0)/60:.1f} min", flush=True)
    res = check_parallel(rows, workers=4, size=10)
    for r in rows:
        r.update({k: res[r["id"]].get(k) for k in ("ok", "err", "nonblank", "moves")})
    with open(os.path.join(W, f"eval_{tag}_n{n}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    def rate(sel):
        return 100.0 * sum(1 for x in sel if x["ok"]) / max(1, len(sel))
    first = [r for r in rows if r["si"] == 0]
    anyok = {}
    for r in rows:
        anyok[r["i"]] = anyok.get(r["i"], False) or bool(r["ok"])
    held = [r for r in first if r["held_out"]]
    seen = [r for r in first if not r["held_out"]]
    s = {"tag": tag, "n": n, "temp": float(os.environ.get("TEMP", 0.8)), "step": ck["step"], "val_loss": round(ck["val"], 3),
         "pass_at_1": round(rate(first), 1), "pass_at_1_held_out_subjects": round(rate(held), 1),
         "pass_at_1_seen_subjects": round(rate(seen), 1), "pass_at_n": round(100.0 * sum(anyok.values()) / len(anyok), 1),
         "moves_at_1": round(100.0 * sum(1 for x in first if x["ok"] and x["moves"]) / len(first), 1)}
    errs = {}
    for r in first:
        if not r["ok"]:
            k = (r["err"] or "blank canvas").split(":")[0][:40]
            errs[k] = errs.get(k, 0) + 1
    s["top_fail_reasons"] = sorted(errs.items(), key=lambda kv: -kv[1])[:8]
    print(json.dumps(s, indent=1))
    json.dump(s, open(os.path.join(W, f"metrics_{tag}_n{n}.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
