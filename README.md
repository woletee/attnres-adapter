# AttnRes-Adapter

**Retroactive Cross-Layer Attention Residuals over a Frozen Transformer**

- **Interactive Visual Post:** [huggingface.co/spaces/Liyew/attnres-adapter](https://huggingface.co/spaces/Liyew/attnres-adapter)
- **Trained Adapter Weights (5.12 MB):** [huggingface.co/Liyew/AttnRes-Qwen3-4B](https://huggingface.co/Liyew/AttnRes-Qwen3-4B)

![AttnRes-Adapter Framework Diagram](assets/attnres-adapter-framework.png)

## What It Does

`AttnRes-Adapter` keeps **100% of a pretrained LLM frozen** (zero LoRA weights) and attaches **8 tiny block-boundary cross-layer attention mixers** (`L4, L8, L12, L16, L20, L24, L28, L32` on `Qwen/Qwen3-4B`). Each mixer lets deeper layers dynamically attend back over cached earlier block states $V = [v_0, v_1, \dots, v_k]$ in a **single forward pass (`T=1`)**, with:

- **Exact step-0 identity:** Per-channel gates $\gamma_\ell$ initialize to `0.0` (`max |Δlogits| = 0.00e+00`).
- **Tiny footprint:** `2,682,880` trainable parameters (**5.12 MB** in BF16 — `0.067%` of `Qwen3-4B`).
- **KV-cache compatible & ~0% latency tax:** Depth-only operations add zero KV-cache memory and run at **`24.25 tok/s`** vs **`22.91 tok/s`** stock on A100-80GB.
- **On-policy verified + KL-anchored training:** Trained on `1,152` verified on-policy `Qwen3-4B` traces (GSM8K, decontaminated Competition Math, unit-test-verified MBPP) with forward-KL anchoring (`β = 0.3`) against frozen stock logits.

## Results (`Qwen/Qwen3-4B` · 714 Problems · Greedy `enable_thinking=False` · A100-80GB)

![AttnRes-Adapter v2 Benchmark Results](assets/attnres-results-chart.png)

| Benchmark | Stock `Qwen3-4B` | `AttnRes v1` *(20.5 MB, off-policy SFT)* | **`AttnRes v2`** *(5.12 MB, on-policy + KL)* | **v2 vs. Stock** |
| :--- | :---: | :---: | :---: | :---: |
| **GSM8K (n=200)** | `88.00%` (176/200) | `79.00%` | **`91.50%` (183/200)** | **`+3.50 pp`** |
| **MATH-500 (n=150)** | `59.33%` (89/150) | `50.00%` | **`59.33%` (89/150)** | **`0.00 pp`** |
| **HumanEval (n=164, unit-tested)** | `79.27%` (130/164) | `64.63%` | **`79.88%` (131/164)** | **`+0.61 pp`** |
| **ARC-Challenge (n=200, OOD)** | `84.00%` (168/200) | `86.50%` | **`84.50%` (169/200)** | **`+0.50 pp`** |
| **4-Suite Macro Avg** | `77.65%` | `70.03%` | **`78.80%`** | **`+1.15 pp`** |
| **Decode Speed (batch=1)** | `22.91 tok/s` | `13.99 tok/s` | **`24.25 tok/s`** | **~0% overhead** |

**3 Wins · 1 Tie · 0 Regressions.**

## Quickstart

```python
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from attnres import AttnResController

model_id = "Qwen/Qwen3-4B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")

ckpt = hf_hub_download("Liyew/AttnRes-Qwen3-4B", "attnres_qwen3_4b_v2.pt")
ctrl = AttnResController.load_adapter(ckpt, device="cuda", dtype=torch.bfloat16)
ctrl.attach(model)
```

## Reproduce on Modal (1× A100-80GB)

```bash
# 1. Run local CPU unit tests (step-0 identity + gradient flow)
python attnres.py

# 2. Run stock baseline eval
modal run modal_attnres.py --step baseline

# 3. Generate verified on-policy traces & train 5.12 MB v2 adapter with KL anchor
modal run modal_attnres.py --step train_v2

# 4. Evaluate v2 across all 4 suites + decode throughput
modal run modal_attnres.py --step eval_v2
```

## License

Apache-2.0.
