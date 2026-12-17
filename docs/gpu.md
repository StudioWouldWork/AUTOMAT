# Running surprise models on a GPU

The laptop never runs models. The local GPU box and rented GPUs run `automat bench surprise` and
write run folders. The laptop copies those folders over and does the analysis and figures.

## Setup on a GPU machine

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <repository-url> automat_research && cd automat_research
uv sync --extra gpu
uv run python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
```

A Blackwell card (RTX 50 series) needs a PyTorch build for CUDA 12.8 or newer, and the current
PyPI wheels include that. If the check above prints an error about `sm_120`, install PyTorch
from the CUDA 12.8 index instead.

## Backends

| Backend | Config | Memory | Notes |
| --- | --- | --- | --- |
| `causal-lm` | `model_id: Qwen/Qwen3-8B`, `quantize: 8bit` | about 9 GB in 8-bit (16 GB in bf16) | MiniCPM-o 4.5's own language backbone: the text-only control |
| `minicpm-o`, `mode: text` | defaults | about 10 GB (language model in 8-bit) | Fits the local GPU. Scores the transcript per word |
| `minicpm-o`, `mode: audio` | defaults; `measure: kl`, `speak` or `entropy` | about 10 GB | Fits the local GPU. No transcript: one value per second on the clip's clock (see below) |

MiniCPM-o loads the full checkpoint (`openbmb/MiniCPM-o-4_5`) with its language model quantized to
8-bit by bitsandbytes (`quantize: 8bit`, the default; `4bit` and `none` also work). The official
int4 GPTQ build needs gptqmodel or auto-gptq, which compile CUDA kernels for one torch version, so
it is not used. Do not install `minicpmo` or `minicpmo-utils` either: the remote code imports them
only to read video files, and the backend tells transformers to skip that import.

### Audio mode

Audio mode hears the clip with no transcript, through the model's own full-duplex loop: it hears
1 s units, and after each one it predicts whether to keep listening or start speaking. The backend
makes it always listen and reads its next-token distribution p_k after each unit, stamped at the
end of that unit. In bits:

- `measure: kl` (default): KL(p_k || p_{k-1}), how far that second moved the prediction (Bayesian
  surprise). The model is nearly sure it should keep listening most of the time, so this sits near
  zero and spikes only on big changes.
- `measure: speak`: log2 P(speak) / P(listen), how much the model wants to respond. It does not
  saturate, so it is the more sensitive curve: it rises when something lands and when sound stops.
- `measure: entropy`: the entropy of p_k.

The bench runs one backend at a time and frees the GPU between them, so a config can list Qwen3-8B and several MiniCPM-o measures on a 16 GB card. Resolution is 1 s, the model's own unit.
Reading the language model at each 0.1 s audio position was tried first and gives no signal (it
predicts a newline with near certainty, broken by attention-sink rows), because nothing is trained
there.

## The probe

```bash
uv run --extra gpu python scripts/probe_minicpm.py   # loads the pinned revision in 8-bit
```

The probe prints MiniCPM-o's submodules, where its language model lives, whether a text forward
pass returns logits, and the signatures of the methods that take audio. Run it after changing
`MINICPM_REVISION` or the transformers pin.

## Example config

```yaml
name: podcast-text-models
clips:
  - id: ep-12
    audio: ../../data/raw/ep-12.wav   # relative to the config file
    transcript: ../../data/corpus/small-hours.jsonl   # common format; the session with id ep-12
models:
  - backend: loudness
  - backend: causal-lm
    options: {model_id: Qwen/Qwen3-8B, quantize: 8bit}
  - backend: minicpm-o
    options: {mode: text}
  - backend: minicpm-o
    options: {mode: audio}
```

## Pinned model code

MiniCPM-o runs its own Python code from the model repo (`trust_remote_code`). The backend and the
probe pin that code to one reviewed commit, `MINICPM_REVISION` in
`src/automat/surprise/minicpm.py`. To move to a newer upstream version, read what changed in the
repo's `.py` files, then update that constant in a PR.
