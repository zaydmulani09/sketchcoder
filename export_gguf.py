import sys, json, torch, numpy as np, gguf
src, tokp, out = sys.argv[1], sys.argv[2], sys.argv[3]
ck = torch.load(src, map_location="cpu")
sd, c = ck["model"], ck["cfg"]
D, L, H, CTX, V = c["D"], c["L"], c["H"], c["CTX"], c["V"]
tj = json.load(open(tokp))
vocab = tj["model"]["vocab"]
toks = [None] * V
for t, i in vocab.items():
    toks[i] = t
for a in tj["added_tokens"]:
    toks[a["id"]] = a["content"]
merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]
special = {a["content"]: a["id"] for a in tj["added_tokens"]}
w = gguf.GGUFWriter(out, "gpt2")
w.add_name("Sketchcoder")
w.add_context_length(CTX)
w.add_embedding_length(D)
w.add_feed_forward_length(4 * D)
w.add_block_count(L)
w.add_head_count(H)
w.add_layer_norm_eps(1e-5)
w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
w.add_tokenizer_model("gpt2")
w.add_tokenizer_pre("gpt-2")
w.add_token_list(toks)
w.add_token_types([gguf.TokenType.CONTROL if t in special else gguf.TokenType.NORMAL for t in toks])
w.add_token_merges(merges)
w.add_bos_token_id(special["<|p|>"])
w.add_eos_token_id(special["<|e|>"])
w.add_pad_token_id(special["<|pad|>"])
w.add_add_bos_token(False)
def put(name, t):
    a = t.detach().float().numpy()
    w.add_tensor(name, a.astype(np.float16) if a.ndim == 2 else a.astype(np.float32))
put("token_embd.weight", sd["tok.weight"])
put("position_embd.weight", sd["pos.weight"])
put("output_norm.weight", sd["ln.weight"]); put("output_norm.bias", sd["ln.bias"])
put("output.weight", sd["tok.weight"])
for i in range(L):
    b = f"blocks.{i}."
    for a, n in (("ln1", "attn_norm"), ("ln2", "ffn_norm"), ("qkv", "attn_qkv"), ("proj", "attn_output"), ("ff.0", "ffn_up"), ("ff.2", "ffn_down")):
        put(f"blk.{i}.{n}.weight", sd[b + a + ".weight"]); put(f"blk.{i}.{n}.bias", sd[b + a + ".bias"])
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
