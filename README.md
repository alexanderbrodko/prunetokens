# prunetokens — LLM vocabulary pruning: shrink model size by removing unused tokens

**Reduce LLM model size by pruning the tokenizer vocabulary — no GPU, no VRAM, no retraining.**
Works directly on `safetensors` checkpoints (Qwen, MiniCPM, Llama-family BPE models), including AWQ-quantized ones.


`pip install prunetokens`

Requirements: `tokenizers`, `safetensors` to read and write file. No VRAM required.  

### Why prune the vocabulary?
Multilingual LLMs ship 130k–250k tokens, but most deployments use only a fraction.
Every unused token still costs embed_tokens + lm_head weights — often 5–20% of the whole model.
Vocabulary pruning (aka tokenizer pruning / vocabulary trimming) removes that dead weight:
smaller download, less VRAM at inference, faster fine-tuning.

### Mode 1. Remove all non-English tokens

`prunetokens /path/to/model_directory_with_safetensors --mode nonlatin`

| Model | Before | After | Saved | Vocab |
|---|---|---|---|---|
| MiniCPM5-1B | 2.1 GB | 1.9 GB | ~10% | 130k → 94k |
| Qwen3.5-9B-AWQ-4bit | 8.5 GB | 6.8 GB | ~20% | 248k → 137k |
| Qwen-3.5-4B-AWQ | 4.1 GB | 3.5 GB | ~14% | 248k → 138k |
| ruadapt-qwen2.5-1.7B | 3.1 GB | 3.0 GB | ~5% | 145k → 97k |

### Mode 2. Keep only tokens that are relevant to your own corpus

`prunetokens /path/to/model_directory_with_safetensors --mode freq --sample text1.txt text2.txt --target-tokens 30000`

| Model | Before | After | Saved | Vocab |
|---|---|---|---|---|
| ruadapt-qwen2.5-1.7B | 3.1 GB | 2.7 GB | ~11% | 145k → 36k |

### FAQ

**Does pruning hurt quality?** For retained vocabulary it is near-lossless.

**Does it work with quantized models?** Yes, AWQ tested.  

**GGUF support?** Unfortunately, no.

**Do I need a GPU?** No.

**Will anything important get removed?** No. `freq` mode keeps every token from your `--sample` files plus special, byte and punctuation tokens, then fills up to `--target-tokens` with similar ones. BPE merge parents are kept too.

***


Pruned models:
- https://huggingface.co/albex123/Qwen3.5-9B-AWQ-4bit-pruned
