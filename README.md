# Sketchcoder 13M

Sketchcoder 13M writes p5.js sketches. You give it a sentence, it gives you one `sketch.js` you can paste into the p5.js editor.

It is a 12.6M parameter model trained from scratch on a 4 core CPU with no GPU, on 6,551 permissively licensed sketches from 1,699 GitHub repos, then improved with one round of best-of-8 self-training against a headless checker.

Weights: [huggingface.co/zaydmulani/sketchcoder-13m](https://huggingface.co/zaydmulani/sketchcoder-13m)
Gallery: [huggingface.co/spaces/zaydmulani/sketchcoder-gallery](https://huggingface.co/spaces/zaydmulani/sketchcoder-gallery)

## Results

200 held-out test prompts. A sketch passes if it runs with no errors and draws something that is not a blank canvas. 80 of the prompts are about subjects that never appear in training.

| Model | Passes | Unseen subjects | Moves |
|---|---|---|---|
| Trained on GitHub data only | 13.5% | 10.0% | 6.5% |
| After one best-of-8 round | **27.0%** | **28.8%** | 13.5% |
| Best of 8 samples, same model | **79.5%** | **75.0%** | 53.5% |

The first two rows take one sample per prompt at temperature 0.3. "Best of 8" counts a prompt as passed if any of 8 samples at temperature 0.5 passes. "Moves" means the canvas changes between frames.

The most common failures are a blank canvas (38 of 200) and redeclaring a `let` variable twice (about 20 of 200).

## How it works

1. `collect.py` searches GitHub for p5.js repos under MIT, Apache-2.0, BSD, ISC, Unlicense or CC0 and pulls their sketch files.
2. `prep.py` strips comments, drops WEBGL sketches and anything that loads an image, sound or font, dedupes, and builds prompts from each repo's name, description and file name.
3. `js/check.js` runs a sketch in jsdom with p5.js 1.11.3 and reports errors, a blank canvas and motion.
4. `train.py` trains a GPT (6 layers, 384 wide, 6 heads, 1024 context, 4,096 token BPE).
5. `rs.py` samples 8 sketches per training prompt at temperature 0.5, keeps the best one that passes the checker, and `train.py` retrains on the originals plus those.
6. `evaluate.py` runs the 200 test prompts through the checker.

No language model wrote any of the training data or prompts. Every training sketch is either from GitHub or written by this model and checked by `check.js`.

## Run it

```bash
pip install transformers torch
```

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("zaydmulani/sketchcoder-13m")
m = AutoModelForCausalLM.from_pretrained("zaydmulani/sketchcoder-13m")
x = tok("<|p|>p5.js: bouncing balls that change color when they hit a wall<|c|>", return_tensors="pt")
y = m.generate(**x, max_new_tokens=900, do_sample=True, temperature=0.3, top_k=40)
print(tok.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True))
```

A GGUF file is in the Hugging Face repo for llama.cpp. The prompt format is `<|p|>your prompt<|c|>` and generation ends at `<|e|>`.

## Train it yourself

```bash
cd js && npm install && cd ..
python3 collect.py
python3 prep.py
HOURS=3 python3 train.py
N=8 TEMP=0.5 python3 rs.py
cat rs/*.jsonl >> extra.jsonl
HOURS=1.5 LR=5e-4 INIT=model/best.pt python3 train.py
TEMP=0.3 python3 evaluate.py 1 final
```

`train.py` also reads `extra.jsonl` if it exists. The released model used 2,690 extra GitHub sketches there (same license rules, no WEBGL or asset loading) on top of `train.jsonl`, plus the 2,748 best-of-8 sketches.

The whole thing took about a day on a 4 core cloud CPU.

## Limits

It is a 12.6M model. Most passing sketches are simple: a few shapes, particles, lines. The checker only proves the sketch runs and draws something, not that it matches the prompt. Mouse and keyboard sketches are only lightly tested.

## Credits and licenses

The training sketches come from 1,699 GitHub repos: 1,363 MIT, 160 Apache-2.0, 84 Unlicense, 84 CC0-1.0, 5 BSD-3-Clause and 3 ISC. Every repo is credited with a link, its license and how many sketches it gave in `CREDITS.md`, and the same list is in `SOURCES.csv`. Thank you to all of those authors.

## License

The weights and code are MIT. Each training sketch keeps its source repo's license.
