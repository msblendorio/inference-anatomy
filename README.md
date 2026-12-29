# Inference Anatomy

**How a GGUF model generates text, and how far you can compress it before it changes.**

A local web app to study inference on the models you already have in [Ollama](https://ollama.com): what is in the file, what happens layer by layer, and which quantization is fastest for the same quality. Texts and models stay on your computer. The interface is in English and Italian: switch with the button at the top right. A sibling of [LLM Anatomy](https://github.com/msblendorio/llm-anatomy) and [JEPA Anatomy](https://github.com/msblendorio/jepa-anatomy).

![The Lab: eleven variants of Llama 3.2 1B compared by speed and quality loss](img/lab.png)

## What you need

- macOS (tested on a Mac with Apple silicon)
- Python 3.10 or later
- Ollama
- llama.cpp: `brew install llama.cpp`

## 1. Download a model

```bash
ollama pull llama3.2:1b-instruct-fp16
```

This is the recommended one: small, well known and 16-bit, so it is a good reference for measuring the loss. Other good choices, all 16-bit GGUF:

| Model | Download | Why |
|---|---|---|
| `qwen3:0.6b-fp16` | 1.5 GB | The lightest |
| `gemma3:1b-it-fp16` | 2.0 GB | A slightly different architecture |
| `qwen3:1.7b-fp16` | 4.1 GB | A middle ground |
| `llama3.2:3b-instruct-fp16` | 6.4 GB | To see whether a larger model copes better with few bits |

## 2. Start the app

```bash
git clone https://github.com/msblendorio/inference-anatomy.git
cd inference-anatomy
bash start.command
```

The first start sets up the Python environment and downloads about 5 MB of text for the measurements. Then http://localhost:8765 opens. To use another port: `bash start.command 8775`. To quit: `Ctrl+C`.

## 3. The tabs

| Tab | What it shows |
|---|---|
| **The GGUF file** | The map of the file to scale, the tensors with their format, the metadata |
| **From prompt to token** | Tokens, attention, the prediction at each layer and what each layer contributes, computed in numpy on the real weights and compared with llama.cpp |
| **Generation** | The alternatives for each token, the effect of temperature, top-k and top-p, reading and writing speed, KV cache memory |
| **Lab** | Creates the quantized variants, measures their speed and fidelity, and picks the fastest within the loss you accept |
| **Sensitivity** | Which groups of tensors tolerate fewer bits |
| **Microscope** | What happens to individual weights as bits and blocks change |

Format names with a dotted underline have an explanation: hover over them or reach them with the Tab key.

## An example: Llama 3.2 1B

Measured on an Apple M5 Pro with 64 GB, starting from the F16 file (2.47 GB, 47.9 tokens/s):

| Variant | Size | Speed | KL divergence | Same top token |
|---|---|---|---|---|
| Q8_0 | 1.31 GB | 1.24× | 0.0005 | 98.8% |
| Q6_K | 1.01 GB | 1.90× | 0.0053 | 96.2% |
| Q5_K_M + imatrix | 904 MB | 1.74× | 0.0103 | 94.7% |
| **Q4_K_M + imatrix** | **800 MB** | **2.04×** | **0.0317** | **90.6%** |
| Q4_0 | 763 MB | 2.37× | 0.1239 | 82.4% |
| Q3_K_M + imatrix | 683 MB | 2.02× | 0.0964 | 84.6% |
| Q2_K | 573 MB | 2.32× | 0.8770 | 54.7% |

- **To stay very close to the original:** Q6_K, almost twice the speed with minimal loss.
- **For the best compromise:** Q4_K_M with imatrix.
- **Going below 4 bits does not pay off here:** Q3_K_M loses fidelity and is no faster than Q4_K_M.
- **Smaller does not always mean faster:** Q5_K_M takes less space than Q6_K, but is slower here.

## How it measures

- **Speed:** `llama-bench`, 512 tokens read and 128 written, average of 5 runs. The gain is relative to the original measured in the same session.
- **Fidelity:** `llama-perplexity` compares the variant's probabilities with the original's on 16 blocks of 512 tokens from WikiText-2. *KL divergence* is zero when they are identical; *same top token* tells how often the most likely choice matches.
- **imatrix:** the importance matrix is computed on a different part of WikiText-2, so the test text stays unseen.
- **Pick:** the fastest variant within the limit wins; if the speed difference is within the noise, the most faithful one wins. The initial limit of 0.05 is a convention of this app: move it to suit your needs.

Variants are deleted after being measured. The Lab shows the commands to recreate the chosen one and add it to Ollama.

## Limits

- **GGUF only.** Models that Ollama stores as safetensors are listed in the menu but cannot be selected.
- **From prompt to token** supports the llama, qwen3 and gemma3 architectures, with prompts of up to 48 tokens, and uses about 4 GB of RAM per billion parameters.
- **The loss is relative to the starting file.** If that is already 4-bit, the test says little.
- **Quality is measured on English encyclopedic text.** For another use, replace `data/eval.txt` and `data/calibration.txt` with your own texts, different from each other, then delete `data/results` and `data/imatrix-*`.
- **Speeds depend on the computer** and on what else is running.

## Common problems

| Problem | Solution |
|---|---|
| The terminal says the port is busy ("La porta 8765 è occupata") | The app may already be open. Otherwise use another port: `bash start.command 8775` |
| The app says another operation is running | The Lab is measuring: wait, or press Stop |
| A model cannot be selected | It is not GGUF: look on ollama.com for a tag with `fp16`, `q8_0` or `gguf` |
| `data` takes up a lot of space | You can delete `data/f16`: it holds 16-bit copies that the app recreates when needed |

## The code

- `engine.py`: the GGUF reader and the transformer in numpy, written to be read.
- `server.py`: the local server, the use of the llama.cpp tools and the lab.
- `web/`: the page. Every text is written in both languages side by side: `tx(italian, english)`.
- `test_app.py`: with the app running, `.venv/bin/python test_app.py` checks that the numpy computation gives the same probabilities as llama.cpp.

Comments in the code are in Italian.

## License

[MIT](LICENSE). Each model downloaded with Ollama has its own license.
