# Characters per token: calibrating estimate_tokens()

Measured 2026-11-07 by `evaluation/measure_tokens.py`.

## Method

- Tokenizer: `typhoon-ai/typhoon2.5-qwen3-4b` (`Qwen2Tokenizer`, 151669 tokens, transformers 5.22.2). The GGUF that Ollama serves as `typhoon` is converted from this repo.
- GGUF check: the file Ollama runs stores 151,936 tokens (267 more than Hugging Face: unused padding entries such as `[PAD151669]`), 0 mismatched ids, 151,387 BPE merges (identical), pre-tokenizer `qwen2`. So Ollama counts the same tokens.
- Text: the 40 frozen test lessons (20 Thai, 20 English, same subjects), each passed through `qgen.text.normalize` first, because chunks are cut from normalized text.
- Characters are Python code points (`len(text)`), including spaces, newlines, Thai vowel signs and tone marks. Tokens are `tokenizer.encode(text, add_special_tokens=False)`, so no chat-template tokens.
- Per-lesson ratio = characters / tokens. Pooled ratio = all characters / all tokens.
- Suggested value = pooled ratio x (1 - 0.05), rounded down to 0.05, so the estimate errs towards too many tokens.

## Per-language ratios

| Language | Lessons | Characters | Tokens | Pooled chars/token | Per-lesson min / mean / max | Visible chars/token | Suggested | In `text.py` |
|---|---|---|---|---|---|---|---|---|
| th | 20 | 138,435 | 78,018 | 1.774 | 1.685 / 1.773 / 1.845 | 1.434 | 1.65 | 1.65 |
| en | 20 | 179,289 | 38,899 | 4.609 | 3.768 / 4.657 / 5.459 | 4.608 | 4.35 | 4.35 |

A Thai character costs 2.6 times as many tokens as an English one: the Qwen3 vocabulary has few long Thai pieces, so most Thai tokens are one or two characters. With the values in `text.py`, a 1200-token chunk holds at most 1,980 Thai characters or 5,220 English ones.

English varies more from lesson to lesson than Thai. The three lowest English ratios are en-sukhothai, en-ayutthaya, en-chao-phraya, whose text is full of Thai names spelled in Latin letters. Dropping every word with a non-ASCII character (Thai script, diacritics) only moves en-sukhothai from 3.77 to 3.89, so the cost is in the plain Latin-letter words: unusual names split into many short tokens.

## Per lesson

| Lesson | Characters | Tokens | Chars/token |
|---|---|---|---|
| en-sukhothai | 9,826 | 2,608 | 3.768 |
| en-ayutthaya | 9,668 | 2,475 | 3.906 |
| en-chao-phraya | 6,734 | 1,711 | 3.936 |
| en-dna | 9,169 | 2,187 | 4.193 |
| en-cell | 9,857 | 2,182 | 4.517 |
| en-moon | 9,026 | 1,996 | 4.522 |
| en-newton-laws | 7,644 | 1,686 | 4.534 |
| en-siamese-revolution | 9,444 | 2,068 | 4.567 |
| en-atom | 9,825 | 2,149 | 4.572 |
| en-greenhouse | 8,995 | 1,912 | 4.704 |
| en-periodic-table | 9,285 | 1,964 | 4.728 |
| en-magnet | 9,767 | 2,059 | 4.744 |
| en-industrial-revolution | 9,416 | 1,980 | 4.756 |
| en-earthquake | 8,570 | 1,801 | 4.758 |
| en-solar-system | 8,340 | 1,742 | 4.788 |
| en-supply-demand | 9,699 | 1,962 | 4.943 |
| en-photosynthesis | 8,187 | 1,649 | 4.965 |
| en-immune-system | 7,506 | 1,406 | 5.339 |
| en-evolution | 9,586 | 1,760 | 5.447 |
| en-ecosystem | 8,745 | 1,602 | 5.459 |
| th-dna | 4,303 | 2,554 | 1.685 |
| th-sukhothai | 8,087 | 4,790 | 1.688 |
| th-photosynthesis | 6,122 | 3,625 | 1.689 |
| th-solar-system | 7,523 | 4,424 | 1.700 |
| th-periodic-table | 8,205 | 4,823 | 1.701 |
| th-ayutthaya | 6,339 | 3,688 | 1.719 |
| th-industrial-revolution | 6,697 | 3,797 | 1.764 |
| th-atom | 4,852 | 2,744 | 1.768 |
| th-cell | 8,195 | 4,632 | 1.769 |
| th-greenhouse | 5,163 | 2,904 | 1.778 |
| th-evolution | 7,701 | 4,321 | 1.782 |
| th-supply-demand | 4,938 | 2,755 | 1.792 |
| th-moon | 8,321 | 4,623 | 1.800 |
| th-siamese-revolution | 4,693 | 2,590 | 1.812 |
| th-immune-system | 8,916 | 4,872 | 1.830 |
| th-magnet | 6,213 | 3,393 | 1.831 |
| th-ecosystem | 8,662 | 4,725 | 1.833 |
| th-chao-phraya | 6,580 | 3,575 | 1.841 |
| th-newton-laws | 8,886 | 4,826 | 1.841 |
| th-earthquake | 8,039 | 4,357 | 1.845 |

## Check on real chunks (max_tokens=1200, min_tokens=300)

Every lesson chunked with the ratios now in `backend/qgen/text.py`; each chunk then tokenized for real.

| Language | Chunks | Estimated tokens min / mean / max | Real tokens min / mean / max | Estimate too low | Real tokens over the limit | Worst real / estimate |
|---|---|---|---|---|---|---|
| th | 108 | 304 / 777 / 1193 | 264 / 722 / 1185 | 9 of 108 | 0 | 1.071 |
| en | 71 | 301 / 581 / 1196 | 255 / 548 / 1190 | 21 of 71 | 0 | 1.255 |

## chunk_lesson speed

| Language | Longest lesson | Characters | First call (s) | Warm call, mean of 5 (s) |
|---|---|---|---|---|
| th | th-immune-system | 8,916 | 0.639 | 0.121 |
| en | en-cell | 9,857 | 0.003 | 0.003 |

The first Thai call includes loading pythainlp's CRF sentence model and newmm dictionary. Almost all of the warm Thai time is `sentence_spans` (pythainlp `sent_tokenize` with `crfcut`); English sentence splitting uses regular expressions only.

The estimate is a ratio, so it is wrong in both directions on single chunks. "Estimate too low" counts chunks whose real token count is above `n_tokens`; the worst case is the largest real/estimate ratio. The limit only has to keep a chunk well inside the generator's context window (8,192 tokens in `OllamaClient`), so even the worst English chunk, a quarter over its estimate, fits with room to spare.

## When to re-run

After changing the generator model or its tokenizer, or `normalize()`. Update `CHARS_PER_TOKEN` in `backend/qgen/text.py` with the suggested values.
