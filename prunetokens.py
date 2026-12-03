#!/usr/bin/env python3
"""
prunetokens — shrink model vocabulary

Modes:
  nonlatin: Remove non-latin tokens
  freq:     Keep tokens by frequency + semantic fill (default 35k tokens)
"""

from safetensors.torch import save_file, load_file
from safetensors import safe_open
import torch
import torch.nn.functional as F
import os
import json
import shutil
import math
from argparse import ArgumentParser
from tokenizers import Tokenizer

# ==================== I/O helpers ====================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def get_dir_size(path):
    return sum(os.path.getsize(os.path.join(path, f)) 
               for f in os.listdir(path) if os.path.isfile(os.path.join(path, f)))

def format_size(size_bytes):
    if size_bytes >= 1e9: return f"{size_bytes / 1e9:.1f} GB"
    if size_bytes >= 1e6: return f"{size_bytes / 1e6:.1f} MB"
    return f"{size_bytes / 1e3:.1f} KB"

# ==================== Tokenizer / config helpers ====================

def load_tokenizer(model_dir):
    tokenizer_json = load_json(os.path.join(model_dir, "tokenizer.json"))
    vocab_path = os.path.join(model_dir, "vocab.json")
    vocab = load_json(vocab_path) if os.path.exists(vocab_path) else tokenizer_json["model"]["vocab"]
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    return tok, tokenizer_json, vocab

def get_added_tokens(tokenizer_json):
    return {e.get("content"): e.get("id") for e in tokenizer_json.get("added_tokens", [])}

def get_all_special_ids(model_dir):
    ids = set()
    special_keys = ["bos_token_id", "eos_token_id", "pad_token_id",
                    "sep_token_id", "cls_token_id", "unk_token_id"]
    for fname in ["config.json", "tokenizer_config.json", "generation_config.json"]:
        fpath = os.path.join(model_dir, fname)
        if not os.path.exists(fpath): continue
        try:
            data = load_json(fpath)
        except: continue
        for key in special_keys:
            if key in data:
                val = data[key]
                ids.update(val) if isinstance(val, list) else ids.add(val)
        if "added_tokens_decoder" in data:
            for id_str in data["added_tokens_decoder"]:
                try: ids.add(int(id_str))
                except: pass
    return ids

def find_embed_lm_head_keys(model_dir, vocab_size):
    embed_key = lm_head_key = None
    for filename in sorted(os.listdir(model_dir)):
        if not filename.endswith(".safetensors"): continue
        with safe_open(os.path.join(model_dir, filename), framework="pt", device="cpu") as f:
            for key in f.keys():
                shape = f.get_slice(key).get_shape()
                if len(shape) >= 2 and shape[0] == vocab_size:
                    kl = key.lower()
                    if embed_key is None and "embed" in kl: embed_key = key
                    if lm_head_key is None and ("lm_head" in kl or "output" in kl): lm_head_key = key
    if embed_key is None: raise ValueError("Could not find embed_tokens!")
    if lm_head_key is None:
        config = load_json(os.path.join(model_dir, "config.json"))
        tied = config.get("tie_word_embeddings", False)
        if "text_config" in config: tied = config["text_config"].get("tie_word_embeddings", tied)
        if not tied: raise ValueError("Could not find lm_head!")
    return embed_key, lm_head_key

# ==================== Mode: nonlatin ====================

def collect_nonlatin_tokens(vocab):
    essential_symbols = {'Ġ', 'Ċ', 'ċ', 'ĉ', 'ð', '¾'}
    to_remove = set()
    for token in vocab:
        if not all(0 < ord(c) < 256 or c in essential_symbols for c in token):
            to_remove.add(token)
            continue
        try: raw = token.encode('latin1')
        except: continue
        if len(raw) > 1 and any(b > 127 for b in raw):
            to_remove.add(token)
    return to_remove

# ==================== Mode: freq + semantic fill ====================

def keep_counts(tok, paths, n):
    g = torch.zeros(n)
    for path in paths:
        print(f"  Reading {path}...")
        with open(path, encoding="utf-8") as f:
            while True:
                txt = f.read(200000)
                if not txt:
                    break
                for tid in tok.encode(txt, add_special_tokens=False).ids:
                    if tid < n:
                        g[tid] += 1
    return g

def load_embedding_weights(model_dir, embed_key):
    for filename in sorted(os.listdir(model_dir)):
        if not filename.endswith(".safetensors"): continue
        with safe_open(os.path.join(model_dir, filename), framework="pt", device="cpu") as f:
            if embed_key in f.keys(): return f.get_tensor(embed_key).float()
    raise ValueError(f"Could not load {embed_key}")

def project_generic(S):
    hi = torch.argsort(S.norm(dim=-1), descending=True)[:max(1000, S.size(0) // 100)]
    gaxis = F.normalize(S[hi].mean(0), dim=0)
    return F.normalize(S - (S @ gaxis)[:, None] * gaxis, dim=-1)

def semantic_fill(S, g, decoded, keep, prot, target, n_seeds=2000, chunk=8192):
    if len(keep) >= target: return keep
    seeds = [v for v in keep if v not in prot and float(g[v]) > 0 and len(decoded[v].strip()) >= 3]
    seeds.sort(key=lambda v: -float(g[v]))
    seeds = seeds[:n_seeds]
    if not seeds: return keep
    Ss = S[seeds]
    pool = [v for v in range(S.size(0)) if v not in keep and v not in prot]
    best = torch.full((S.size(0),), -2.0)
    for i in range(0, len(pool), chunk):
        idx = pool[i:i + chunk]
        best[idx] = (S[idx] @ Ss.T).max(1).values
    add = sorted(pool, key=lambda v: -float(best[v]))[:target - len(keep)]
    if add:
        print(f"semantic fill: +{len(add)} (seeds={len(seeds)}, min_sim={float(best[add[-1]]):.3f})")
        print("  top :", [decoded[v] for v in add[:15]])
        mid = len(add) // 2
        print("  mid :", [decoded[v] for v in add[mid:mid + 15]])
        print("  tail:", [decoded[v] for v in add[-15:]])
    return keep | set(add)

def merge_protect(merges, vocab, id2raw, keep_ids):
    need = {id2raw[i] for i in keep_ids}
    def pair_of(m): return m if isinstance(m, list) else m.split()
    for m in reversed(merges):
        p = pair_of(m)
        if len(p) == 2 and (p[0] + p[1]) in need:
            need.add(p[0]); need.add(p[1])
    return {vocab[s] for s in need if s in vocab}

def protected_ids(decoded, extra_ids):
    prot = set(extra_ids)
    for i, s in enumerate(decoded):
        if len(s) <= 1: prot.add(i)
        elif s.strip() == "": prot.add(i)
        elif all(not c.isalnum() for c in s): prot.add(i)
        elif s.isdigit(): prot.add(i)
    return prot

def frequency_prune(model_dir, sample_paths, vocab, merges, added_tokens, special_tokens_ids, target_kept):
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    n = max(vocab.values()) + 1
    id2raw = {i: "" for i in range(n)}
    for s, i in vocab.items(): id2raw[i] = s
    
    print(f"Counting tokens in {len(sample_paths)} sample file(s)...")
    g = keep_counts(tok, sample_paths, n)
    
    decoded = []
    for i in range(n):
        try: s = tok.decode([i], skip_special_tokens=False)
        except: s = ""
        decoded.append(s or "")
    
    added_ids = set(added_tokens.values())
    all_special = get_all_special_ids(model_dir)
    prot = protected_ids(decoded, added_ids | all_special)
    
    base_keep = {v for v in range(n) if v in prot or float(g[v]) >= 1.0}
    print(f"Base keep: {len(base_keep)} tokens (protected={len(prot)})")
    
    if target_kept > len(base_keep):
        print("Loading embeddings for semantic fill...")
        config = load_json(os.path.join(model_dir, "config.json"))
        vocab_size = config.get("vocab_size") or config.get("text_config", {}).get("vocab_size")
        embed_key, _ = find_embed_lm_head_keys(model_dir, vocab_size)
        S = load_embedding_weights(model_dir, embed_key)
        S = project_generic(S)
        base_keep = semantic_fill(S, g, decoded, base_keep, prot, target_kept)
    
    need = merge_protect(merges, vocab, id2raw, base_keep)
    keep_ids = base_keep | need
    print(f"Merge protect: +{len(need - base_keep)} tokens, total keep: {len(keep_ids)}")
    
    to_remove = set()
    for token, idx in vocab.items():
        if idx not in keep_ids: to_remove.add(token)
    return to_remove

# ==================== Mapping & surgery ====================

def create_mapping(vocab, tokens_to_remove, added_tokens, special_tokens_ids):
    """Создаёт mapping в отсортированном порядке ID (как в оригинале)"""
    vocab_full = {**vocab, **added_tokens}
    
    # Собираем все ID, которые остаются
    kept_ids = set()
    for token, idx in vocab_full.items():
        if token not in tokens_to_remove or token in added_tokens or idx in special_tokens_ids:
            kept_ids.add(idx)
    
    # ВАЖНО: сортируем для детерминированного порядка (как в оригинале)
    kept_sorted = sorted(kept_ids)
    
    # Создаём mapping: old_id -> new_id
    mapping = {old_id: new_id for new_id, old_id in enumerate(kept_sorted)}
    
    # Создаём new_vocab в том же порядке
    id2token = {idx: token for token, idx in vocab_full.items()}
    new_vocab = {id2token[old_id]: new_id for old_id, new_id in mapping.items()}
    
    return mapping, new_vocab

def slice_rows(W, mapping, rows):
    """Создаёт тензор размера rows, заполняя по mapping"""
    out = W.new_zeros((rows, W.size(1)))
    for old_idx, new_idx in mapping.items():
        out[new_idx] = W[old_idx]
    return out

def update_tokenizer(vocab, new_vocab, mapping, model_dir, output_path):
    tokenizer_json = load_json(os.path.join(model_dir, "tokenizer.json"))
    tokenizer_json["model"]["vocab"] = new_vocab
    
    updated_added = {}
    for entry in tokenizer_json.get("added_tokens", []):
        old_id = entry.get("id")
        if old_id not in mapping: continue
        entry["id"] = mapping[old_id]
        updated_added[entry.get("content")] = mapping[old_id]
    
    original_merges = tokenizer_json["model"].get("merges", [])
    updated_merges = []
    for merge_pair in original_merges:
        tokens = merge_pair if isinstance(merge_pair, list) else merge_pair.split()
        if len(tokens) != 2: continue
        a, b = tokens
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            updated_merges.append(merge_pair)
    tokenizer_json["model"]["merges"] = updated_merges
    
    save_json(os.path.join(output_path, "tokenizer.json"), tokenizer_json)
    save_json(os.path.join(output_path, "vocab.json"), new_vocab)
    if updated_added:
        save_json(os.path.join(output_path, "added_tokens.json"), updated_added)
    
    config_path = os.path.join(model_dir, "tokenizer_config.json")
    if os.path.exists(config_path):
        tokenizer_config = load_json(config_path)
        decoder = tokenizer_config.get("added_tokens_decoder", {})
        updated_decoder = {}
        for old_id, info in decoder.items():
            try: old_id_int = int(old_id)
            except: continue
            if old_id_int in mapping:
                updated_decoder[str(mapping[old_id_int])] = info
        tokenizer_config["added_tokens_decoder"] = updated_decoder
        save_json(os.path.join(output_path, "tokenizer_config.json"), tokenizer_config)

def update_config(mapping, model_dir, output_path, rows):
    config = load_json(os.path.join(model_dir, "config.json"))
    special_keys = ["bos_token_id", "eos_token_id", "pad_token_id",
                    "sep_token_id", "cls_token_id", "unk_token_id"]
    
    def update_dict(d):
        for key in special_keys:
            if key in d:
                val = d[key]
                if isinstance(val, list):
                    d[key] = [mapping.get(x, x) for x in val]
                else:
                    d[key] = mapping.get(val, val)
        d["vocab_size"] = rows
        if "padded_vocab_size" in d:
            d["padded_vocab_size"] = rows
    
    update_dict(config)
    if "text_config" in config:
        update_dict(config["text_config"])
    config["_name_or_path"] = output_path
    save_json(os.path.join(output_path, "config.json"), config)

def process_shards(model_dir, output_path, mapping, rows, embed_key, lm_head_key, pad_multiple):
    print("Copying files...")
    for item in os.listdir(model_dir):
        src = os.path.join(model_dir, item)
        dst = os.path.join(output_path, item)
        if os.path.isfile(src):
            if item == "generation_config.json":
                gc = load_json(src)
                for key in ["eos_token_id", "bos_token_id", "pad_token_id"]:
                    if key in gc:
                        val = gc[key]
                        gc[key] = [mapping.get(x, x) for x in val] if isinstance(val, list) else mapping.get(val, val)
                save_json(dst, gc)
            else:
                shutil.copy2(src, dst)
    
    target_keys = {embed_key}
    if lm_head_key: target_keys.add(lm_head_key)
    
    shards_to_modify = {}
    index_file = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_file):
        index_data = load_json(index_file)
        weight_map = index_data.get("weight_map", {})
        for key in target_keys:
            if key in weight_map:
                shards_to_modify.setdefault(weight_map[key], []).append(key)
    else:
        for file in os.listdir(model_dir):
            if not file.endswith(".safetensors"): continue
            with safe_open(os.path.join(model_dir, file), framework="pt", device="cpu") as f:
                for key in target_keys:
                    if key in f.keys():
                        shards_to_modify.setdefault(file, []).append(key)
    
    for shard_file, keys in shards_to_modify.items():
        print(f"Processing shard: {shard_file} (keys: {keys})")
        data = load_file(os.path.join(model_dir, shard_file))
        if embed_key in keys:
            data[embed_key] = slice_rows(data[embed_key], mapping, rows)
        if lm_head_key and lm_head_key in keys:
            data[lm_head_key] = slice_rows(data[lm_head_key], mapping, rows)
        save_file(data, os.path.join(output_path, shard_file), metadata={'format': 'pt'})

def save_removed_tokens(tokens_to_remove, output_path):
    with open(os.path.join(output_path, "removed_tokens.txt"), "w", encoding="utf-8") as f:
        for token in sorted(tokens_to_remove):
            f.write(token + "\n")

# ==================== Main ====================

def main():
    parser = ArgumentParser(description="Prune model vocabulary")
    parser.add_argument("model_dir")
    parser.add_argument("--mode", required=True, choices=["nonlatin", "freq"])
        parser.add_argument("--sample", nargs="+", help="Sample text with tokens to keep.")
    parser.add_argument("--target-tokens", type=int, default=35000)
    parser.add_argument("--pad-multiple", type=int, default=64)
    parser.add_argument("--output")
    args = parser.parse_args()
    
    model_dir = os.path.normpath(args.model_dir)
    output_path = args.output or (model_dir + "_pruned")
    os.makedirs(output_path, exist_ok=True)
    
    tok, tokenizer_json, vocab = load_tokenizer(model_dir)
    added_tokens = get_added_tokens(tokenizer_json)
    all_special = get_all_special_ids(model_dir)
    
    config = load_json(os.path.join(model_dir, "config.json"))
    old_vocab_size = config.get("vocab_size") or config.get("text_config", {}).get("vocab_size")
    if old_vocab_size is None: raise ValueError("Could not determine vocab_size!")
    
    print(f"Old vocab size: {old_vocab_size}")
    embed_key, lm_head_key = find_embed_lm_head_keys(model_dir, old_vocab_size)
    
    tokens_to_remove = set()
    print(f'Vocab size: {len(vocab)}')
    
    if args.mode == "nonlatin":
        print("Mode: Remove non-latin tokens")
        tokens_to_remove = collect_nonlatin_tokens(vocab)
    else:
        if not args.sample:
            raise ValueError("--sample required for freq mode")
        print(f"Mode: Frequency pruning (target={args.target_tokens}, files={len(args.sample)})")
        merges = tokenizer_json["model"].get("merges", [])
        tokens_to_remove = frequency_prune(
            model_dir, args.sample, vocab, merges, added_tokens,
            all_special, args.target_tokens
        )
    
    print(f'Marked {len(tokens_to_remove)} tokens to remove')
    
    # Создаём mapping (теперь в отсортированном порядке!)
    mapping, new_vocab = create_mapping(vocab, tokens_to_remove, added_tokens, all_special)
    
    # Padding до кратности pad_multiple (заполняем нулями, как в оригинале)
    rows = len(mapping)
    if args.pad_multiple > 1 and rows % args.pad_multiple != 0:
        rows = math.ceil(rows / args.pad_multiple) * args.pad_multiple
        print(f"Padding vocab to multiple {args.pad_multiple}: {len(mapping)} → {rows} rows")
    
    process_shards(model_dir, output_path, mapping, rows, embed_key, lm_head_key, args.pad_multiple)
    update_tokenizer(vocab, new_vocab, mapping, model_dir, output_path)
    update_config(mapping, model_dir, output_path, rows)
    save_removed_tokens(tokens_to_remove, output_path)
    
    print(f"Done! New vocab size: {len(new_vocab)}, embedding rows: {rows}")
    
    model_name = os.path.basename(model_dir)
    before_size = get_dir_size(model_dir)
    after_size = get_dir_size(output_path)
    saved_pct = (before_size - after_size) / before_size * 100 if before_size > 0 else 0
    print(f"\n| {model_name} | {format_size(before_size)} | {format_size(after_size)} | ~{saved_pct:.0f}% | {round(old_vocab_size/1000)}k → {round(len(new_vocab)/1000)}k |")

if __name__ == "__main__":
    main()