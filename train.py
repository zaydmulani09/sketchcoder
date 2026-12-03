import json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(W, "model")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(0)
SPECIAL = ["<|pad|>", "<|p|>", "<|c|>", "<|e|>"]
CTX = int(os.environ.get("CTX", 1024))
D, L, H = int(os.environ.get("DIM", 384)), int(os.environ.get("LAYERS", 6)), int(os.environ.get("HEADS", 6))
HOURS = float(os.environ.get("HOURS", 3.0))
VOCAB = 4096
LR = float(os.environ.get("LR", 1e-3))

def load(p):
    return [json.loads(l) for l in open(p)]

def fmt(prompt, code):
    return "<|p|>" + prompt.strip() + "<|c|>" + code.strip() + "\n<|e|>"

def build_tok(rows):
    tp = os.path.join(OUT, "tokenizer.json")
    if os.path.exists(tp):
        return Tokenizer.from_file(tp)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), min_frequency=2)
    tok.train_from_iterator((p + "\n" + r["code"] for r in rows for p in r["prompts"][:1]), tr)
    tok.save(tp)
    return tok

class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv, s.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        s.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, 2)
        q, k, v = [t.view(B, T, H, C // H).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + s.ff(s.ln2(x))

class GPT(nn.Module):
    def __init__(s, V):
        super().__init__()
        s.tok, s.pos = nn.Embedding(V, D), nn.Embedding(CTX, D)
        s.blocks = nn.ModuleList([Block() for _ in range(L)])
        s.ln = nn.LayerNorm(D)
        s.head = nn.Linear(D, V, bias=False)
        s.head.weight = s.tok.weight
        s.apply(s._init)
    def _init(s, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)
    def forward(s, idx):
        T = idx.shape[1]
        x = s.tok(idx) + s.pos(torch.arange(T))
        for b in s.blocks:
            x = b(x)
        return s.head(s.ln(x))

def encode_rows(tok, rows, all_prompts=True):
    seqs = []
    c_id = tok.token_to_id("<|c|>")
    for r in rows:
        ps = r["prompts"] if all_prompts else r["prompts"][:1]
        for p in ps:
            ids = tok.encode(fmt(p, r["code"])).ids
            if len(ids) > CTX:
                continue
            ci = ids.index(c_id) if c_id in ids else 0
            seqs.append((ids, ci))
    return seqs

def batches(seqs, bs, rng):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + rng.random() * 40)
    groups = [order[i:i + bs] for i in range(0, len(order), bs)]
    rng.shuffle(groups)
    for g in groups:
        T = max(len(seqs[i][0]) for i in g)
        x = torch.zeros(len(g), T, dtype=torch.long)
        m = torch.zeros(len(g), T)
        for j, i in enumerate(g):
            ids, ci = seqs[i]
            x[j, :len(ids)] = torch.tensor(ids)
            m[j, :len(ids)] = 1.0
            m[j, :ci] = 0.2
        yield x, m

def loss_fn(model, x, m):
    logits = model(x[:, :-1])
    l = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none")
    w = m[:, 1:].reshape(-1)
    return (l * w).sum() / w.sum()

def main():
    tr, va = load(os.path.join(W, "train.jsonl")), load(os.path.join(W, "val.jsonl"))
    if os.path.exists(os.path.join(W, "extra.jsonl")):
        tr = tr + load(os.path.join(W, "extra.jsonl"))
    tok = build_tok(tr)
    V = tok.get_vocab_size()
    trs, vas = encode_rows(tok, tr), encode_rows(tok, va, all_prompts=False)
    ntok = sum(len(s[0]) for s in trs)
    model = GPT(V)
    init = os.environ.get("INIT")
    if init:
        model.load_state_dict(torch.load(init, map_location="cpu")["model"])
    npar = sum(p.numel() for p in model.parameters())
    log = open(os.path.join(OUT, "train.log"), "a")
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
    P(f"seqs {len(trs)} tokens {ntok} val {len(vas)} params {npar/1e6:.1f}M vocab {V} ctx {CTX}")
    TOKB = int(os.environ.get("TOKB", 6000))
    avg = ntok / len(trs)
    bs = max(1, int(TOKB / avg))
    steps_per_epoch = math.ceil(len(trs) / bs)
    it = batches(trs, bs, random.Random(1))
    for i in range(8):
        if i == 3:
            t0 = time.time()
        x, m = next(it)
        l = loss_fn(model, x, m); l.backward()
    model.zero_grad()
    dt = (time.time() - t0) / 5 * 1.08
    total = int(HOURS * 3600 / max(dt, 0.05))
    P(f"bs {bs} step ~{dt:.2f}s planned steps {total} (~{total/steps_per_epoch:.1f} epochs)")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    warm = 200
    def lr_at(s):
        if s < warm:
            return LR * s / warm
        return 1e-4 + 0.5 * (LR - 1e-4) * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm))))
    step, ep, best = 0, 0, 1e9
    rng = random.Random(0)
    t0 = time.time()
    deadline = t0 + HOURS * 3600
    while step < total and time.time() < deadline:
        ep += 1
        for x, m in batches(trs, bs, rng):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            model.train()
            l = loss_fn(model, x, m)
            opt.zero_grad(); l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1
            if step % 100 == 0:
                P(f"ep {ep} step {step}/{total} loss {l.item():.3f} lr {lr_at(step):.2e} {(time.time()-t0)/60:.1f} min")
            if step % 1000 == 0 or step >= total or time.time() >= deadline:
                model.eval()
                with torch.no_grad():
                    vl = [loss_fn(model, vx, vm).item() for vx, vm in batches(vas, 8, random.Random(0))]
                v = sum(vl) / len(vl)
                P(f"VAL step {step} loss {v:.3f}")
                if v < best:
                    best = v
                    torch.save({"model": model.state_dict(), "cfg": {"D": D, "L": L, "H": H, "CTX": CTX, "V": V}, "step": step, "val": v}, os.path.join(OUT, "best.pt"))
            if step >= total or time.time() >= deadline:
                break
    P(f"TRAIN_DONE steps {step} best_val {best:.3f} {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
