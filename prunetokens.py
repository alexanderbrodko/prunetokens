#!/usr/bin/env python3

from safetensors.torch import save_file, load_file
from safetensors import safe_open
import torch
import os
import json
import shutil
from sys import argv

def collect_nonlatin_tokens(vocab, tokens_to_remove):
    essential_symbols = {'Ġ', 'Ċ', 'ċ', 'ĉ', 'ð', '¾'}
    
    for token, index in vocab.items():
        # Оригинальная проверка
        if not all(0 < ord(c) < 256 or c in essential_symbols for c in token):
            tokens_to_remove.add(token)
            continue
        
        # Дополнительная: удаляем если есть байты > 127
        try:
            raw = token.encode('latin1')
        except:
            continue
        
        # Одиночный байт — не трогаем
        if len(raw) <= 1:
            continue
        
        # Если есть хотя бы один байт > 127 — удаляем
        if any(b > 127 for b in raw):
            tokens_to_remove.add(token)

def collect_low_influence_tokens(embedding_weights, vocab, tokens_to_remove, influence_threshold=0.02):
    token_weights = {}
    for token, token_idx in vocab.items():
        token_embedding = embedding_weights[token_idx]
        weight_sum = torch.norm(token_embedding, p=2).item()
        token_weights[token] = weight_sum

    max_influence = max(token_weights.values())
    threshold = influence_threshold * max_influence
    low_influence_tokens = {token: idx for token, idx in vocab.items() if token_weights[token] < threshold}
    tokens_to_remove.update(low_influence_tokens)

def update_embedding_layer(data, embed_key, old_to_new_mapping):
    original_weights = data[embed_key]
    original_vocab_size, embedding_dim = original_weights.size()
    
    new_weights = original_weights.new_zeros((len(old_to_new_mapping), embedding_dim))
    for old_idx, new_idx in old_to_new_mapping.items():
        new_weights[new_idx] = original_weights[old_idx]
    
    data[embed_key] = new_weights

def update_output_layer(data, lm_head_key, old_to_new_mapping):
    original_weights = data[lm_head_key]
    original_vocab_size, output_dim = original_weights.size()
    
    new_weights = original_weights.new_zeros((len(old_to_new_mapping), output_dim))
    for old_idx, new_idx in old_to_new_mapping.items():
        new_weights[new_idx] = original_weights[old_idx]
    
    data[lm_head_key] = new_weights

def create_prune_mapping(embedding_weights, vocab, tokens_to_remove, added_tokens, special_tokens_ids):
    vocab_full = {**vocab, **added_tokens}
    values = {}
    for token, idx in vocab_full.items():
        values.setdefault(idx, []).append(token)

    for token, idx in vocab_full.items():
        if len(values[idx]) > 1:
            print('Duplicate tokens with id=', idx, values[idx])

    new_vocab = {}
    i = 0
    for token, idx in vocab_full.items():
        if token not in tokens_to_remove or token in added_tokens or idx in special_tokens_ids:
            new_vocab[token] = i
            i += 1

    old_to_new_mapping = {vocab_full[token]: idx for token, idx in new_vocab.items()}
    return old_to_new_mapping, new_vocab

def update_file_json(name, model_dir, output_path):
    return json.load(open(os.path.join(model_dir, name), "r", encoding="utf-8")), open(os.path.join(output_path, name), "w", encoding="utf-8")

def update_tokenizer_with_mapping(original_vocab, new_vocab, old_to_new_mapping, model_dir, output_path):
    tokenizer_json, tokenizer_file = update_file_json('tokenizer.json', model_dir, output_path)
    tokenizer_json["model"]["vocab"] = new_vocab

    updated_added_tokens = {}
    for token_entry in tokenizer_json.get("added_tokens", []):
        original_id = token_entry.get("id")
        token = token_entry.get("content")
        if original_id not in old_to_new_mapping:
            print('In added tokens: no token', token, original_id, 'in embedding')
            continue
        new_idx = old_to_new_mapping[original_id]
        token_entry["id"] = new_idx
        updated_added_tokens[token] = new_idx

    original_merges = tokenizer_json["model"].get("merges", [])
    
    updated_merges = []

    for merge_pair in original_merges:
        if isinstance(merge_pair, list):
            merging_tokens = merge_pair
        elif isinstance(merge_pair, str):
            merging_tokens = merge_pair.split()
        else:
            continue

        if len(merging_tokens) != 2:
            continue

        a, b = merging_tokens

        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            updated_merges.append(merge_pair)

    tokenizer_json["model"]["merges"] = updated_merges

    json.dump(tokenizer_json, tokenizer_file, ensure_ascii=False, indent=2)
    tokenizer_file.close()

    with open(os.path.join(output_path, "vocab.json"), "w", encoding="utf-8") as vocab_file:
        json.dump(new_vocab, vocab_file, ensure_ascii=False, indent=2)

    if updated_added_tokens:
        with open(os.path.join(output_path, "added_tokens.json"), "w", encoding="utf-8") as added_tokens_file:
            json.dump(updated_added_tokens, added_tokens_file, ensure_ascii=False, indent=2)

    tokenizer_config_path = os.path.join(model_dir, 'tokenizer_config.json')
    if os.path.exists(tokenizer_config_path):
        tokenizer_config, tokenizer_config_file = update_file_json('tokenizer_config.json', model_dir, output_path)
        added_tokens_decoder = tokenizer_config.get("added_tokens_decoder", {})
        updated_added_tokens_decoder = {}
        for old_id, token_info in added_tokens_decoder.items():
            old_id_int = int(old_id)
            if old_id_int in old_to_new_mapping:
                new_idx = old_to_new_mapping[old_id_int]
                updated_added_tokens_decoder[str(new_idx)] = token_info
        tokenizer_config["added_tokens_decoder"] = updated_added_tokens_decoder
        json.dump(tokenizer_config, tokenizer_config_file, ensure_ascii=False, indent=2)
        tokenizer_config_file.close()
    else:
        print("tokenizer_config.json not found, skipping")

def update_config_special_tokens(old_to_new_mapping, model_dir, output_path):
    config_path = os.path.join(model_dir, 'config.json')
    output_config_path = os.path.join(output_path, 'config.json')
    
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    special_tokens = ["bos_token_id", "eos_token_id", "pad_token_id", "sep_token_id", "cls_token_id", "unk_token_id"]
    new_vocab_size = len(old_to_new_mapping)

    def update_dict(d):
        for token_name in special_tokens:
            if token_name in d:
                old_id = d[token_name]
                if isinstance(old_id, list):
                    d[token_name] = [old_to_new_mapping.get(oid, oid) for oid in old_id]
                else:
                    d[token_name] = old_to_new_mapping.get(old_id, old_id)
        
        d["vocab_size"] = new_vocab_size
        if "padded_vocab_size" in d:
            d["padded_vocab_size"] = new_vocab_size

    update_dict(config)
    
    if "text_config" in config:
        update_dict(config["text_config"])
        
    config["_name_or_path"] = output_path

    with open(output_config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

def save_removed_tokens(tokens_to_remove, output_path):
    with open(os.path.join(output_path, "removed_tokens.txt"), "w", encoding="utf-8") as f:
        for token in tokens_to_remove:
            f.write(token + "\n")

def find_embed_and_lm_head_keys(model_dir, old_vocab_size):
    """Автоматически находит ключи эмбеддингов и lm_head в safetensors файлах"""
    embed_key = None
    lm_head_key = None
    all_keys = []

    for filename in sorted(os.listdir(model_dir)):
        if filename.endswith(".safetensors"):
            filepath = os.path.join(model_dir, filename)
            with safe_open(filepath, framework="pt", device="cpu") as f:
                for key in f.keys():
                    val = f.get_slice(key)
                    shape = val.get_shape()
                    all_keys.append((key, shape))

                    if len(shape) >= 2 and shape[0] == old_vocab_size:
                        key_lower = key.lower()

                        if embed_key is None and "embed" in key_lower:
                            embed_key = key
                            print(f"Found embed key: {key} with shape {shape}")

                        if lm_head_key is None and "lm_head" in key_lower:
                            lm_head_key = key
                            print(f"Found lm_head key: {key} with shape {shape}")

    if embed_key is None:
        print("\nAll keys found in safetensors files:")
        for key, shape in sorted(all_keys):
            print(f"  {key}: {shape}")
        raise ValueError("Could not find embed_tokens weight in any safetensors file!")

    if lm_head_key is None:
        # Проверяем tie_word_embeddings в config
        config_path = os.path.join(model_dir, 'config.json')
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        tied = config.get("tie_word_embeddings", False)
        if "text_config" in config:
            tied = config["text_config"].get("tie_word_embeddings", tied)

        if tied:
            print("tie_word_embeddings=True, lm_head shares weights with embed_tokens")
        else:
            print("\nAll keys found in safetensors files:")
            for key, shape in sorted(all_keys):
                print(f"  {key}: {shape}")
            raise ValueError("Could not find lm_head weight in any safetensors file!")

    return embed_key, lm_head_key

def process_sharded_model(model_dir, output_path, old_to_new_mapping, embed_key, lm_head_key):
    print("Copying shards and config files...")
    for item in os.listdir(model_dir):
        src = os.path.join(model_dir, item)
        dst = os.path.join(output_path, item)
        if os.path.isfile(src):
            shutil.copy2(src, dst)

    target_keys = {embed_key}
    if lm_head_key is not None:
        target_keys.add(lm_head_key)

    shards_to_modify = {}

    index_file = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file, 'r', encoding='utf-8') as f:
            index_data = json.load(f)
        weight_map = index_data.get("weight_map", {})
        for key in target_keys:
            if key in weight_map:
                shard_file = weight_map[key]
                shards_to_modify.setdefault(shard_file, []).append(key)
    else:
        print("Index file not found, scanning all safetensors files...")
        for file in os.listdir(model_dir):
            if file.endswith(".safetensors"):
                filepath = os.path.join(model_dir, file)
                with safe_open(filepath, framework="pt", device="cpu") as f:
                    keys = f.keys()
                    for key in target_keys:
                        if key in keys:
                            shards_to_modify.setdefault(file, []).append(key)

    if not shards_to_modify:
        raise ValueError(f"Could not find {embed_key} or {lm_head_key} in any shard!")

    for shard_file, keys in shards_to_modify.items():
        print(f"Processing shard: {shard_file} (keys: {keys})")
        src_path = os.path.join(model_dir, shard_file)
        dst_path = os.path.join(output_path, shard_file)

        data = load_file(src_path)

        if embed_key in keys:
            update_embedding_layer(data, embed_key, old_to_new_mapping)
        if lm_head_key is not None and lm_head_key in keys:
            update_output_layer(data, lm_head_key, old_to_new_mapping)

        save_file(data, dst_path, metadata={'format': 'pt'})

def get_dir_size(path):
    total = 0
    for item in os.listdir(path):
        filepath = os.path.join(path, item)
        if os.path.isfile(filepath):
            total += os.path.getsize(filepath)
    return total

def format_size(size_bytes):
    if size_bytes >= 1e9:
        return f"{size_bytes / 1e9:.1f} GB"
    elif size_bytes >= 1e6:
        return f"{size_bytes / 1e6:.1f} MB"
    return f"{size_bytes / 1e3:.1f} KB"

def main():

    if len(argv) != 2:
        raise ValueError("Usage: prunetokens <path_to_model_dir>")

    model_dir = os.path.normpath(argv[1])
    output_path = model_dir + "_pruned"
    os.makedirs(output_path, exist_ok=True)

    # Загрузка токенизатора и словаря
    tokenizer_json_path = os.path.join(model_dir, "tokenizer.json")
    with open(tokenizer_json_path, "r", encoding="utf-8") as tokenizer_file:
        tokenizer_json = json.load(tokenizer_file)

    if os.path.exists(os.path.join(model_dir, "vocab.json")):
        with open(os.path.join(model_dir, "vocab.json"), "r", encoding="utf-8") as vocab_file:
            vocab = json.load(vocab_file)
    else:
        vocab = tokenizer_json["model"]["vocab"]

    added_tokens = {}
    for token_entry in tokenizer_json.get("added_tokens", []):
        added_tokens[token_entry.get("content")] = token_entry.get("id")

    special_tokens_ids = []
    with open(os.path.join(model_dir, 'config.json'), "r", encoding="utf-8") as config_file:
        config = json.load(config_file)
        for token_name in ["bos_token_id", "eos_token_id", "pad_token_id", "sep_token_id", "cls_token_id", "unk_token_id"]:
            if token_name in config:
                idx = config[token_name]
                if isinstance(idx, list):
                    special_tokens_ids.extend(idx)
                else:
                    special_tokens_ids.append(idx)

    # Определяем старый vocab_size из конфига
    old_vocab_size = config.get("vocab_size")
    if old_vocab_size is None and "text_config" in config:
        old_vocab_size = config["text_config"].get("vocab_size")
    if old_vocab_size is None:
        raise ValueError("Could not determine old vocab_size from config.json")

    print(f"Old vocab size: {old_vocab_size}")

    # Автоматически находим ключи эмбеддингов и lm_head
    embed_key, lm_head_key = find_embed_and_lm_head_keys(model_dir, old_vocab_size)

    # Загружаем веса эмбеддингов для создания маппинга
    print("Loading embedding weights for mapping creation...")
    embed_weights = None
    for filename in sorted(os.listdir(model_dir)):
        if filename.endswith(".safetensors"):
            filepath = os.path.join(model_dir, filename)
            with safe_open(filepath, framework="pt", device="cpu") as f:
                if embed_key in f.keys():
                    embed_weights = f.get_tensor(embed_key)
                    break

    if embed_weights is None:
        raise ValueError(f"Could not load {embed_key}")

    # Сбор токенов на удаление
    tokens_to_remove = set()
    print('Vocab size', len(vocab))
    collect_nonlatin_tokens(vocab, tokens_to_remove)
    # collect_low_influence_tokens(embed_weights, vocab, tokens_to_remove)  # Раскомментируйте, если нужно
    print('Marked', len(tokens_to_remove), 'to remove')

    # Создание маппинга
    old_to_new_mapping, new_vocab = create_prune_mapping(embed_weights, vocab, tokens_to_remove, added_tokens, special_tokens_ids)

    # Обработка шардов и сохранение
    process_sharded_model(model_dir, output_path, old_to_new_mapping, embed_key, lm_head_key)

    # Обновление конфигов и токенизатора
    update_tokenizer_with_mapping(vocab, new_vocab, old_to_new_mapping, model_dir, output_path)
    update_config_special_tokens(old_to_new_mapping, model_dir, output_path)
    save_removed_tokens(tokens_to_remove, output_path)

    print(f"Done! New size: {len(new_vocab)} vocab, {len(old_to_new_mapping)} embedding")

    model_name = os.path.basename(model_dir)
    before_size = get_dir_size(model_dir)
    after_size = get_dir_size(output_path)
    saved_pct = (before_size - after_size) / before_size * 100 if before_size > 0 else 0

    old_vk = round(old_vocab_size / 1000)
    new_vk = round(len(new_vocab) / 1000)

    print(f"\n| {model_name} | {format_size(before_size)} | {format_size(after_size)} | ~{saved_pct:.0f}% | {old_vk}k → {new_vk}k |")


if __name__ == "__main__":
    main()
