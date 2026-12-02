`pip install prunetokens`

Requirements: `tokenizers`, `safetensors` to read and write file. No VRAM required.

### Remove all non-English tokens from the model

`prunetokens /path/to/model_directory_with_safetensors --mode nonlatin`

| Model | Before | After | Saved | Vocab |
|---|---|---|---|---|
| MiniCPM5-1B | 2.1 GB | 1.9 GB | ~10% | 130k → 94k |
| Qwen3.5-9B-AWQ-4bit | 8.5 GB | 6.8 GB | ~20% | 248k → 137k |
| Qwen-3.5-4B-AWQ | 4.1 GB | 3.5 GB | ~14% | 248k → 138k |
| ruadapt-qwen2.5-1.7B | 3.1 GB | 3.0 GB | ~5% | 145k → 97k |

### Keep only tokens that are relevant to your own vocabulary

`prunetokens /path/to/model_directory_with_safetensors --mode freq --dict samples.txt --target-tokens 30000`

| Model | Before | After | Saved | Vocab |
|---|---|---|---|---|
| ruadapt-qwen2.5-1.7B | 3.1 GB | 2.7 GB | ~11% | 145k → 36k |

***


Pruned models:
- https://huggingface.co/albex123/Qwen3.5-9B-AWQ-4bit-pruned
