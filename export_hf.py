import sys, torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
src, tokp, out = sys.argv[1], sys.argv[2], sys.argv[3]
ck = torch.load(src, map_location="cpu")
sd, cfg = ck["model"], ck["cfg"]
D, L, H, CTX, V = cfg["D"], cfg["L"], cfg["H"], cfg["CTX"], cfg["V"]
tok = PreTrainedTokenizerFast(tokenizer_file=tokp, bos_token="<|p|>", eos_token="<|e|>", pad_token="<|pad|>", additional_special_tokens=["<|c|>"])
conf = GPT2Config(vocab_size=V, n_positions=CTX, n_embd=D, n_layer=L, n_head=H, activation_function="gelu",
    resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, layer_norm_epsilon=1e-5, tie_word_embeddings=True,
    bos_token_id=tok.convert_tokens_to_ids("<|p|>"), eos_token_id=tok.convert_tokens_to_ids("<|e|>"), pad_token_id=tok.convert_tokens_to_ids("<|pad|>"))
m = GPT2LMHeadModel(conf)
n = {"transformer.wte.weight": sd["tok.weight"], "transformer.wpe.weight": sd["pos.weight"],
     "transformer.ln_f.weight": sd["ln.weight"], "transformer.ln_f.bias": sd["ln.bias"], "lm_head.weight": sd["tok.weight"]}
for i in range(L):
    b, h = f"blocks.{i}.", f"transformer.h.{i}."
    for a, c in (("ln1", "ln_1"), ("ln2", "ln_2")):
        n[h + c + ".weight"], n[h + c + ".bias"] = sd[b + a + ".weight"], sd[b + a + ".bias"]
    for a, c in (("qkv", "attn.c_attn"), ("proj", "attn.c_proj"), ("ff.0", "mlp.c_fc"), ("ff.2", "mlp.c_proj")):
        n[h + c + ".weight"], n[h + c + ".bias"] = sd[b + a + ".weight"].t().contiguous(), sd[b + a + ".bias"]
missing, unexpected = m.load_state_dict(n, strict=False)
print("missing", [k for k in missing if not k.endswith("attn.bias") and not k.endswith("masked_bias")], "unexpected", unexpected)
m.save_pretrained(out)
tok.save_pretrained(out)
