"""Modal GPU experiment for AttnRes-Adapter over frozen Qwen/Qwen3-4B.

Usage:
  modal run modal_attnres.py --step baseline
  modal run modal_attnres.py --step train
  modal run modal_attnres.py --step eval_adapted
  modal run modal_attnres.py --step all
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import re
import time
from typing import Any, Dict, List, Optional

import modal

APP_NAME = "attnres-adapter-qwen3-4b"
MODEL_ID = "Qwen/Qwen3-4B"
VOL_NAME = "attnres-exp-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "transformers>=4.51.0",
        "datasets>=3.0.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.26.0",
        "numpy",
    )
    .add_local_file(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "attnres.py"),
        remote_path="/root/attnres.py",
    )
)


# -------------------- Evaluation Helpers --------------------

def _extract_gsm8k_num(text: str) -> Optional[str]:
    # Prefer #### answer or \boxed{...}, fallback to last number
    m = re.search(r"####\s*([-+]?\d[\d,\.]*)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    boxed = _extract_boxed(text)
    if boxed is not None:
        m2 = re.search(r"[-+]?\d[\d,\.]*", boxed)
        if m2:
            return m2.group(0).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip(".")
    return None


def _extract_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _norm_math(ans: Optional[str]) -> str:
    if not ans:
        return ""
    s = ans.strip()
    s = s.replace("\\$", "").replace("$", "").replace(",", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\text{", "").replace("\\mathrm{", "")
    s = re.sub(r"\s+", "", s)
    if s.endswith("}") and s.count("{") < s.count("}"):
        s = s[:-1]
    return s.lower()


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    return text


def _exec_humaneval_worker(code_str: str, q: multiprocessing.Queue):
    try:
        ns: Dict[str, Any] = {}
        exec(code_str, ns)
        q.put(True)
    except Exception:
        q.put(False)


def _check_humaneval(prompt: str, completion: str, test_code: str, entry_point: str, timeout: float = 3.0) -> bool:
    code_body = _extract_code(completion)
    # If model wrote the full function including def entry_point, use it directly; else append to prompt
    if f"def {entry_point}" in code_body:
        full_code = f"{prompt}\n\n{code_body}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        full_code = f"{prompt}{code_body}\n\n{test_code}\n\ncheck({entry_point})\n"

    q: multiprocessing.Queue = multiprocessing.Queue()
    p = multiprocessing.Process(target=_exec_humaneval_worker, args=(full_code, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return False
    return bool(q.get()) if not q.empty() else False


def _extract_mc_letter(text: str) -> str:
    m = re.search(r"(?:Answer|answer)\s*[:\-]?\s*\(?([A-E])\)?", text)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-E])\b", text.strip())
    if m2:
        return m2.group(1).upper()
    return ""


def _format_chat(tokenizer, user_msg: str, system_msg: str = "You are a helpful, precise assistant.") -> str:
    msgs = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _batch_generate(model, tokenizer, prompts: List[str], max_new_tokens: int = 512, batch_size: int = 16) -> List[str]:
    import torch

    outputs: List[str] = []
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        new_tokens = gen[:, in_len:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        outputs.extend(decoded)
    return outputs


# -------------------- Modal Functions --------------------

@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={"/vol": vol},
)
def run_eval(mode: str = "stock", adapter_filename: str = "attnres_qwen3_4b.pt") -> Dict[str, Any]:
    import sys
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/vol/hf_cache/hub"
    os.environ["HF_DATASETS_CACHE"] = "/vol/hf_cache/datasets"
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from attnres import AttnResController

    t0 = time.time()

    print(f"[{mode}] Loading {MODEL_ID} in BF16...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir="/vol/hf_cache/hub")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        cache_dir="/vol/hf_cache/hub",
    )
    model.eval()

    ctrl = None
    adapter_stats: Dict[str, Any] = {}
    if mode == "adapted":
        adapter_path = os.path.join("/vol/checkpoints", adapter_filename)
        print(f"[{mode}] Loading AttnRes-Adapter from {adapter_path}...")
        ctrl = AttnResController.load_adapter(adapter_path, device="cuda", dtype=torch.bfloat16)
        ctrl.eval()
        ctrl.attach(model)
        adapter_stats["trainable_params"] = ctrl.num_trainable_params()
        adapter_stats["size_mb_bf16"] = round(ctrl.size_mb_bf16(), 2)
        gamma_norms = {
            int(k): round(torch.tanh(m.gamma.float()).abs().mean().item(), 5)
            for k, m in ctrl.mixers.items()
        }
        adapter_stats["layer_mean_abs_gate"] = gamma_norms

    # 1. Throughput benchmark (batch=1, 256 tokens, greedy)
    bench_prompt = _format_chat(tokenizer, "Explain step by step how binary search works and give a Python implementation.")
    enc_b = tokenizer(bench_prompt, return_tensors="pt").to("cuda")
    # Warmup
    with torch.inference_mode():
        _ = model.generate(**enc_b, max_new_tokens=32, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    ts = time.time()
    with torch.inference_mode():
        out_b = model.generate(**enc_b, max_new_tokens=256, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    dt = time.time() - ts
    gen_toks = out_b.shape[1] - enc_b["input_ids"].shape[1]
    tok_per_sec = gen_toks / max(dt, 1e-6)
    print(f"[{mode}] Decode speed: {tok_per_sec:.2f} tok/s ({gen_toks} tokens in {dt:.2f}s)")

    # Capture cross-layer attention heatmap on a representative math/code prompt
    if ctrl is not None:
        ctrl.enable_attn_capture(True)
        with torch.inference_mode():
            _ = model(**enc_b, use_cache=False)
        adapter_stats["cross_layer_attn_heatmap"] = ctrl.get_attn_summary()
        ctrl.enable_attn_capture(False)

    results: Dict[str, Any] = {
        "mode": mode,
        "model_id": MODEL_ID,
        "decode_tok_per_sec": round(tok_per_sec, 2),
        "adapter_stats": adapter_stats,
        "suites": {},
    }

    # 2. GSM8K (200 test problems)
    print(f"[{mode}] Evaluating GSM8K (n=200)...")
    gsm = load_dataset("openai/gsm8k", "main", split="test").select(range(200))
    gsm_prompts = [
        _format_chat(
            tokenizer,
            f"Solve the following math problem step by step. Put your final numeric answer after ####.\n\nProblem: {ex['question']}",
        )
        for ex in gsm
    ]
    gsm_outs = _batch_generate(model, tokenizer, gsm_prompts, max_new_tokens=512, batch_size=32)
    gsm_correct = 0
    for ex, pred in zip(gsm, gsm_outs):
        gold = _extract_gsm8k_num(ex["answer"])
        got = _extract_gsm8k_num(pred)
        if gold is not None and got is not None and gold == got:
            gsm_correct += 1
    results["suites"]["gsm8k_200"] = {
        "n": 200,
        "correct": gsm_correct,
        "accuracy": round(100.0 * gsm_correct / 200, 2),
    }
    print(f"[{mode}] GSM8K: {gsm_correct}/200 ({results['suites']['gsm8k_200']['accuracy']}%)")

    # 3. MATH-500 (150 test problems)
    print(f"[{mode}] Evaluating MATH-500 (n=150)...")
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test").select(range(150))
    m500_prompts = [
        _format_chat(
            tokenizer,
            f"Solve this competition math problem step by step and put your final answer inside \\boxed{{}}.\n\nProblem: {ex['problem']}",
        )
        for ex in m500
    ]
    m500_outs = _batch_generate(model, tokenizer, m500_prompts, max_new_tokens=768, batch_size=24)
    m500_correct = 0
    for ex, pred in zip(m500, m500_outs):
        gold = _norm_math(ex["answer"])
        got = _norm_math(_extract_boxed(pred))
        if gold and got and gold == got:
            m500_correct += 1
    results["suites"]["math500_150"] = {
        "n": 150,
        "correct": m500_correct,
        "accuracy": round(100.0 * m500_correct / 150, 2),
    }
    print(f"[{mode}] MATH-500: {m500_correct}/150 ({results['suites']['math500_150']['accuracy']}%)")

    # 4. HumanEval (all 164 Python coding problems)
    print(f"[{mode}] Evaluating HumanEval (n=164)...")
    he = load_dataset("openai/openai_humaneval", split="test")
    he_prompts = [
        _format_chat(
            tokenizer,
            f"Complete the following Python function. Return ONLY valid Python code inside a ```python``` block.\n\n```python\n{ex['prompt']}```",
            system_msg="You are an expert Python programmer. Write clean, correct, complete Python functions.",
        )
        for ex in he
    ]
    he_outs = _batch_generate(model, tokenizer, he_prompts, max_new_tokens=512, batch_size=32)
    he_correct = 0
    for ex, pred in zip(he, he_outs):
        if _check_humaneval(ex["prompt"], pred, ex["test"], ex["entry_point"]):
            he_correct += 1
    results["suites"]["humaneval_164"] = {
        "n": len(he),
        "correct": he_correct,
        "accuracy": round(100.0 * he_correct / len(he), 2),
    }
    print(f"[{mode}] HumanEval: {he_correct}/{len(he)} ({results['suites']['humaneval_164']['accuracy']}%)")

    # 5. ARC-Challenge (200 out-of-domain regression check)
    print(f"[{mode}] Evaluating ARC-Challenge (n=200)...")
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").select(range(200))
    arc_prompts = []
    arc_golds = []
    for ex in arc:
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        # Normalize numeric labels 1..4 -> A..D
        norm_labels = [chr(ord("A") + i) if lbl.isdigit() else lbl.upper() for i, lbl in enumerate(labels)]
        gold_raw = ex["answerKey"]
        gold_lbl = chr(ord("A") + int(gold_raw) - 1) if gold_raw.isdigit() else gold_raw.upper()
        arc_golds.append(gold_lbl)
        opts = "\n".join(f"{l}) {t}" for l, t in zip(norm_labels, texts))
        arc_prompts.append(
            _format_chat(
                tokenizer,
                f"Answer the multiple-choice science question. Respond with 'Answer: X' where X is the single letter.\n\nQuestion: {ex['question']}\n{opts}",
            )
        )
    arc_outs = _batch_generate(model, tokenizer, arc_prompts, max_new_tokens=64, batch_size=32)
    arc_correct = sum(1 for g, o in zip(arc_golds, arc_outs) if _extract_mc_letter(o) == g)
    results["suites"]["arc_challenge_200"] = {
        "n": 200,
        "correct": arc_correct,
        "accuracy": round(100.0 * arc_correct / 200, 2),
    }
    print(f"[{mode}] ARC-Challenge: {arc_correct}/200 ({results['suites']['arc_challenge_200']['accuracy']}%)")

    accs = [v["accuracy"] for v in results["suites"].values()]
    results["macro_avg"] = round(sum(accs) / len(accs), 2)
    results["elapsed_sec"] = round(time.time() - t0, 1)

    os.makedirs("/vol/results", exist_ok=True)
    out_file = f"/vol/results/eval_{mode}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    vol.commit()
    print(f"[{mode}] DONE in {results['elapsed_sec']}s | Macro Avg: {results['macro_avg']}%")
    return results


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={"/vol": vol},
)
def train_attnres(
    num_gsm8k: int = 1000,
    num_math: int = 1000,
    num_code: int = 1000,
    epochs: int = 2,
    lr: float = 2e-3,
    batch_size: int = 16,
    micro_batch: int = 2,
    max_len: int = 1024,
    adapter_filename: str = "attnres_qwen3_4b.pt",
) -> Dict[str, Any]:
    import random
    import sys
    sys.path.insert(0, "/root")
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from attnres import AttnResController

    os.environ["HF_HOME"] = "/vol/hf_cache"
    torch.manual_seed(42)
    random.seed(42)
    t0 = time.time()

    print(f"[train] Loading {MODEL_ID} in BF16 (100% frozen)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()  # Keep frozen base in eval mode (no dropout noise)

    num_layers = model.config.num_hidden_layers
    hidden_size = model.config.hidden_size
    ctrl = AttnResController(
        num_layers=num_layers,
        hidden_size=hidden_size,
        block_size=4,
        start_layer=4,
        r_q=16,
        r_v=48,
    ).to(device="cuda", dtype=torch.bfloat16)

    # Verify step-0 bit-for-bit identity on real Qwen3-4B logits!
    test_inp = tokenizer("What is 2 + 2?", return_tensors="pt").to("cuda")
    with torch.inference_mode():
        base_logits = model(**test_inp, use_cache=False).logits.clone()
    ctrl.attach(model)
    with torch.inference_mode():
        init_logits = model(**test_inp, use_cache=False).logits
    init_max_diff = (init_logits - base_logits).abs().max().item()
    print(f"[train] Step-0 Identity check on Qwen3-4B: max_diff = {init_max_diff:.2e}")
    assert init_max_diff == 0.0, f"Identity violated! max_diff={init_max_diff}"

    # Verify 100% of base model is frozen
    base_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert base_trainable == 0, f"Base model has {base_trainable} trainable params!"
    print(
        f"[train] Adapter trainable params: {ctrl.num_trainable_params():,} "
        f"({ctrl.size_mb_bf16():.2f} MB in BF16) | Base trainable: 0"
    )

    # Build clean, decontaminated 3k training set
    print("[train] Loading & formatting training datasets...")
    math500_test = set(load_dataset("HuggingFaceH4/MATH-500", split="test")["problem"])

    examples: List[tuple[str, str, str]] = []  # (system, user, assistant)

    gsm_tr = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=42).select(range(num_gsm8k))
    for ex in gsm_tr:
        examples.append((
            "You are a helpful, precise assistant.",
            f"Solve the following math problem step by step. Put your final numeric answer after ####.\n\nProblem: {ex['question']}",
            ex["answer"],
        ))

    math_tr = load_dataset("qwedsacf/competition_math", split="train").shuffle(seed=42)
    added_math = 0
    for ex in math_tr:
        if ex["problem"] in math500_test:
            continue
        examples.append((
            "You are a helpful, precise assistant.",
            f"Solve this competition math problem step by step and put your final answer inside \\boxed{{}}.\n\nProblem: {ex['problem']}",
            ex["solution"],
        ))
        added_math += 1
        if added_math >= num_math:
            break

    code_tr = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train").shuffle(seed=42)
    added_code = 0
    for ex in code_tr:
        if ex.get("lang", "").lower() != "python":
            continue
        examples.append((
            "You are an expert Python programmer. Write clean, correct, complete Python functions.",
            ex["problem"],
            ex["solution"],
        ))
        added_code += 1
        if added_code >= num_code:
            break

    random.shuffle(examples)
    print(f"[train] Total training examples: {len(examples)} (gsm={num_gsm8k}, math={added_math}, python={added_code})")

    # Pre-tokenize with assistant-only loss masking
    tokenized: List[tuple[List[int], List[int]]] = []
    for sys_msg, user_msg, asst_msg in examples:
        prompt_str = _format_chat(tokenizer, user_msg, sys_msg)
        full_str = prompt_str + asst_msg + tokenizer.eos_token
        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
        if len(f_ids) > max_len:
            f_ids = f_ids[:max_len]
        if len(p_ids) >= len(f_ids) - 4:
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        tokenized.append((f_ids, labels))

    print(f"[train] Tokenized usable examples: {len(tokenized)}")

    grad_accum = batch_size // micro_batch
    total_opt_steps = (len(tokenized) // batch_size) * epochs
    warmup_steps = max(10, int(0.05 * total_opt_steps))

    # Keep adapter master weights in fp32 for clean AdamW updates (zero BF16 rounding loss)
    ctrl.to(device="cuda", dtype=torch.float32)
    optimizer = torch.optim.AdamW(ctrl.parameters(), lr=lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ctrl.train()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    opt_step = 0
    loss_history = []
    running_loss = 0.0

    for ep in range(epochs):
        random.shuffle(tokenized)
        n_batches = len(tokenized) // batch_size
        for b_idx in range(n_batches):
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for m_idx in range(grad_accum):
                start = b_idx * batch_size + m_idx * micro_batch
                chunk = tokenized[start : start + micro_batch]
                max_l = max(len(x[0]) for x in chunk)
                input_ids = torch.full((micro_batch, max_l), pad_id, dtype=torch.long, device="cuda")
                attn_mask = torch.zeros((micro_batch, max_l), dtype=torch.long, device="cuda")
                labels = torch.full((micro_batch, max_l), -100, dtype=torch.long, device="cuda")
                for r_i, (ids, lbs) in enumerate(chunk):
                    L = len(ids)
                    input_ids[r_i, :L] = torch.tensor(ids, dtype=torch.long, device="cuda")
                    attn_mask[r_i, :L] = 1
                    labels[r_i, :L] = torch.tensor(lbs, dtype=torch.long, device="cuda")

                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False)
                loss = out.loss / grad_accum
                loss.backward()
                batch_loss += loss.item()

            torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            opt_step += 1
            running_loss += batch_loss

            if opt_step == 1 or opt_step % 25 == 0 or opt_step == total_opt_steps:
                avg_l = running_loss / (1 if opt_step == 1 else (25 if opt_step % 25 == 0 else (opt_step % 25)))
                if opt_step > 1:
                    running_loss = 0.0
                else:
                    running_loss = 0.0
                mean_gate = sum(
                    torch.tanh(m.gamma.float()).abs().mean().item() for m in ctrl.mixers.values()
                ) / len(ctrl.mixers)
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"[train] ep={ep+1}/{epochs} step={opt_step}/{total_opt_steps} "
                    f"loss={avg_l:.4f} mean|tanh(g)|={mean_gate:.4f} lr={cur_lr:.2e}"
                )
                loss_history.append({
                    "step": opt_step,
                    "loss": round(avg_l, 4),
                    "mean_abs_gate": round(mean_gate, 5),
                    "lr": round(cur_lr, 6),
                })

    os.makedirs("/vol/checkpoints", exist_ok=True)
    ckpt_path = os.path.join("/vol/checkpoints", adapter_filename)
    ctrl.save_adapter(ckpt_path)

    summary = {
        "model_id": MODEL_ID,
        "adapter_path": ckpt_path,
        "trainable_params": ctrl.num_trainable_params(),
        "size_mb_bf16": round(ctrl.size_mb_bf16(), 2),
        "step0_identity_max_diff": init_max_diff,
        "num_examples": len(tokenized),
        "total_opt_steps": opt_step,
        "elapsed_sec": round(time.time() - t0, 1),
        "loss_history": loss_history,
    }
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    print(f"[train] Saved {ckpt_path} ({summary['size_mb_bf16']} MB) in {summary['elapsed_sec']}s")
    return summary


def _check_mbpp(completion: str, test_list: List[str], timeout: float = 3.0) -> bool:
    code_body = _extract_code(completion)
    tests = "\n".join(test_list)
    full_code = f"{code_body}\n\n{tests}\n"
    q: multiprocessing.Queue = multiprocessing.Queue()
    p = multiprocessing.Process(target=_exec_humaneval_worker, args=(full_code, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return False
    return bool(q.get()) if not q.empty() else False


def _batch_sample(model, tokenizer, prompts: List[str], max_new_tokens: int = 512, batch_size: int = 32, temp: float = 0.7) -> List[str]:
    import torch

    outputs: List[str] = []
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temp,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        outputs.extend(decoded)
    return outputs


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={"/vol": vol},
)
def train_attnres_v2(
    num_gsm: int = 200,
    num_math: int = 350,
    num_mbpp: int = 250,
    k_samples: int = 2,
    epochs: int = 2,
    lr: float = 5e-4,
    kl_beta: float = 0.3,
    batch_size: int = 16,
    micro_batch: int = 2,
    max_len: int = 1024,
    adapter_filename: str = "attnres_qwen3_4b_v2.pt",
) -> Dict[str, Any]:
    import random
    import sys
    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/vol/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/vol/hf_cache/hub"
    os.environ["HF_DATASETS_CACHE"] = "/vol/hf_cache/datasets"
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from attnres import AttnResController

    torch.manual_seed(42)
    random.seed(42)
    t0 = time.time()

    print(f"[v2] Loading {MODEL_ID} in BF16 (100% frozen)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir="/vol/hf_cache/hub")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        cache_dir="/vol/hf_cache/hub",
    )
    model.eval()

    # Step 1: On-policy verified rejection sampling (or load cached)
    cache_path = "/vol/data/onpolicy_v2.json"
    os.makedirs("/vol/data", exist_ok=True)
    if os.path.exists(cache_path):
        print(f"[v2] Loading cached on-policy traces from {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            examples = json.load(f)
    else:
        print("[v2] Generating verified ON-POLICY traces from Qwen3-4B...")
        examples = []
        math500_test = set(load_dataset("HuggingFaceH4/MATH-500", split="test")["problem"])

        # 1a. GSM8K train
        gsm_tr = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=42).select(range(num_gsm))
        gsm_prompts, gsm_meta = [], []
        for ex in gsm_tr:
            u = f"Solve the following math problem step by step. Put your final numeric answer after ####.\n\nProblem: {ex['question']}"
            p = _format_chat(tokenizer, u)
            g = _extract_gsm8k_num(ex["answer"])
            for _ in range(k_samples):
                gsm_prompts.append(p)
                gsm_meta.append((u, g))
        gsm_outs = _batch_sample(model, tokenizer, gsm_prompts, max_new_tokens=512, batch_size=32)
        gsm_kept = 0
        for (u, g), out in zip(gsm_meta, gsm_outs):
            if g is not None and _extract_gsm8k_num(out) == g:
                examples.append(["You are a helpful, precise assistant.", u, out])
                gsm_kept += 1
        print(f"[v2] GSM8K on-policy verified: {gsm_kept}/{len(gsm_prompts)}")

        # 1b. Competition Math train (decontaminated against MATH-500)
        math_tr = load_dataset("qwedsacf/competition_math", split="train").shuffle(seed=42)
        math_prompts, math_meta = [], []
        count_m = 0
        for ex in math_tr:
            if ex["problem"] in math500_test:
                continue
            g = _norm_math(_extract_boxed(ex["solution"]))
            if not g:
                continue
            u = f"Solve this competition math problem step by step and put your final answer inside \\boxed{{}}.\n\nProblem: {ex['problem']}"
            p = _format_chat(tokenizer, u)
            for _ in range(k_samples):
                math_prompts.append(p)
                math_meta.append((u, g))
            count_m += 1
            if count_m >= num_math:
                break
        math_outs = _batch_sample(model, tokenizer, math_prompts, max_new_tokens=768, batch_size=24)
        math_kept = 0
        for (u, g), out in zip(math_meta, math_outs):
            if _norm_math(_extract_boxed(out)) == g:
                examples.append(["You are a helpful, precise assistant.", u, out])
                math_kept += 1
        print(f"[v2] MATH on-policy verified: {math_kept}/{len(math_prompts)}")

        # 1c. MBPP Python train (real unit-test verified!)
        mbpp_tr = load_dataset("google-research-datasets/mbpp", split="train").shuffle(seed=42).select(range(min(num_mbpp, 374)))
        mbpp_prompts, mbpp_meta = [], []
        sys_code = "You are an expert Python programmer. Write clean, correct, complete Python functions."
        for ex in mbpp_tr:
            tests_preview = "\n".join(ex["test_list"][:2])
            u = (
                f"Write a Python function to solve the following task. Return ONLY valid Python code inside a ```python``` block.\n\n"
                f"Task: {ex['text']}\n\nExample assertions:\n```python\n{tests_preview}\n```"
            )
            p = _format_chat(tokenizer, u, sys_code)
            for _ in range(k_samples):
                mbpp_prompts.append(p)
                mbpp_meta.append((u, ex["test_list"]))
        mbpp_outs = _batch_sample(model, tokenizer, mbpp_prompts, max_new_tokens=512, batch_size=32)
        mbpp_kept = 0
        for (u, tlist), out in zip(mbpp_meta, mbpp_outs):
            if _check_mbpp(out, tlist):
                examples.append([sys_code, u, out])
                mbpp_kept += 1
        print(f"[v2] MBPP on-policy unit-test verified: {mbpp_kept}/{len(mbpp_prompts)}")

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(examples, f)
        vol.commit()

    random.shuffle(examples)
    print(f"[v2] Total verified on-policy training traces: {len(examples)}")

    # Step 2: Attach 8-block boundary AttnRes-Adapter (~5.12 MB)
    ctrl = AttnResController(
        num_layers=model.config.num_hidden_layers,
        hidden_size=model.config.hidden_size,
        block_size=4,
        start_layer=4,
        r_q=16,
        r_v=48,
        block_boundary_only=True,
    ).to(device="cuda", dtype=torch.bfloat16)

    test_inp = tokenizer("What is 2 + 2?", return_tensors="pt").to("cuda")
    with torch.inference_mode():
        base_logits = model(**test_inp, use_cache=False).logits.clone()
    ctrl.attach(model)
    with torch.inference_mode():
        init_logits = model(**test_inp, use_cache=False).logits
    init_max_diff = (init_logits - base_logits).abs().max().item()
    print(f"[v2] Step-0 Identity check: max_diff={init_max_diff:.2e} | layers={ctrl.adapted_layers} | size={ctrl.size_mb_bf16():.2f} MB")
    assert init_max_diff == 0.0

    # Tokenize with assistant-only masking
    tokenized: List[tuple[List[int], List[int]]] = []
    for sys_msg, user_msg, asst_msg in examples:
        prompt_str = _format_chat(tokenizer, user_msg, sys_msg)
        full_str = prompt_str + asst_msg + tokenizer.eos_token
        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
        if len(f_ids) > max_len:
            f_ids = f_ids[:max_len]
        if len(p_ids) >= len(f_ids) - 4:
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        tokenized.append((f_ids, labels))

    ctrl.to(device="cuda", dtype=torch.float32)
    optimizer = torch.optim.AdamW(ctrl.parameters(), lr=lr, weight_decay=0.01)
    grad_accum = batch_size // micro_batch
    total_opt_steps = max(1, (len(tokenized) // batch_size) * epochs)
    warmup_steps = max(5, int(0.08 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ctrl.train()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    opt_step = 0
    loss_history = []

    for ep in range(epochs):
        random.shuffle(tokenized)
        n_batches = len(tokenized) // batch_size
        for b_idx in range(n_batches):
            optimizer.zero_grad(set_to_none=True)
            ce_acc, kl_acc = 0.0, 0.0
            for m_idx in range(grad_accum):
                start = b_idx * batch_size + m_idx * micro_batch
                chunk = tokenized[start : start + micro_batch]
                max_l = max(len(x[0]) for x in chunk)
                input_ids = torch.full((micro_batch, max_l), pad_id, dtype=torch.long, device="cuda")
                attn_mask = torch.zeros((micro_batch, max_l), dtype=torch.long, device="cuda")
                labels = torch.full((micro_batch, max_l), -100, dtype=torch.long, device="cuda")
                for r_i, (ids, lbs) in enumerate(chunk):
                    L = len(ids)
                    input_ids[r_i, :L] = torch.tensor(ids, dtype=torch.long, device="cuda")
                    attn_mask[r_i, :L] = 1
                    labels[r_i, :L] = torch.tensor(lbs, dtype=torch.long, device="cuda")

                # Frozen stock reference logits (zero extra model memory!)
                ctrl.set_bypass(True)
                with torch.no_grad():
                    ref_logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
                ctrl.set_bypass(False)

                # Adapted forward pass
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels, use_cache=False)
                loss_ce = out.loss

                # Masked forward KL(p_stock || p_adapted) on assistant tokens only
                shift_ad = out.logits[:, :-1, :].float()
                shift_ref = ref_logits[:, :-1, :].float()
                shift_lbl = labels[:, 1:]
                valid = shift_lbl != -100
                if valid.any():
                    log_p_ad = F.log_softmax(shift_ad[valid], dim=-1)
                    log_p_ref = F.log_softmax(shift_ref[valid], dim=-1)
                    loss_kl = F.kl_div(log_p_ad, log_p_ref, log_target=True, reduction="batchmean")
                else:
                    loss_kl = torch.tensor(0.0, device="cuda")

                loss = (loss_ce + kl_beta * loss_kl) / grad_accum
                loss.backward()
                ce_acc += loss_ce.item() / grad_accum
                kl_acc += loss_kl.item() / grad_accum

            torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            opt_step += 1

            if opt_step == 1 or opt_step % 20 == 0 or opt_step == total_opt_steps:
                mean_gate = sum(
                    torch.tanh(m.gamma.float()).abs().mean().item() for m in ctrl.mixers.values()
                ) / len(ctrl.mixers)
                print(
                    f"[v2] ep={ep+1}/{epochs} step={opt_step}/{total_opt_steps} "
                    f"ce={ce_acc:.4f} kl={kl_acc:.4f} mean|tanh(g)|={mean_gate:.4f} lr={scheduler.get_last_lr()[0]:.2e}"
                )
                loss_history.append({
                    "step": opt_step,
                    "ce": round(ce_acc, 4),
                    "kl": round(kl_acc, 4),
                    "mean_abs_gate": round(mean_gate, 5),
                })

    os.makedirs("/vol/checkpoints", exist_ok=True)
    ckpt_path = os.path.join("/vol/checkpoints", adapter_filename)
    ctrl.save_adapter(ckpt_path)

    summary = {
        "version": "v2_onpolicy_kl_8block",
        "model_id": MODEL_ID,
        "adapter_path": ckpt_path,
        "adapted_layers": ctrl.adapted_layers,
        "trainable_params": ctrl.num_trainable_params(),
        "size_mb_bf16": round(ctrl.size_mb_bf16(), 2),
        "step0_identity_max_diff": init_max_diff,
        "num_examples": len(tokenized),
        "total_opt_steps": opt_step,
        "kl_beta": kl_beta,
        "elapsed_sec": round(time.time() - t0, 1),
        "loss_history": loss_history,
    }
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/train_v2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    print(f"[v2] Saved {ckpt_path} ({summary['size_mb_bf16']} MB) in {summary['elapsed_sec']}s")
    return summary


@app.local_entrypoint()
def main(step: str = "all"):
    out_dir = os.path.dirname(os.path.abspath(__file__))
    if step in ("baseline", "all"):
        res_base = run_eval.remote(mode="stock")
        with open(os.path.join(out_dir, "eval_stock.json"), "w", encoding="utf-8") as f:
            json.dump(res_base, f, indent=2)
        print("BASELINE:", json.dumps(res_base, indent=2))

    if step in ("train", "all"):
        res_tr = train_attnres.remote()
        with open(os.path.join(out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump(res_tr, f, indent=2)
        print("TRAIN DONE:", res_tr["elapsed_sec"], "s | final loss:", res_tr["loss_history"][-1])

    if step in ("eval_adapted", "all"):
        res_ad = run_eval.remote(mode="adapted")
        with open(os.path.join(out_dir, "eval_adapted.json"), "w", encoding="utf-8") as f:
            json.dump(res_ad, f, indent=2)
        print("ADAPTED:", json.dumps(res_ad, indent=2))

    if step in ("train_v2", "v2"):
        res_tr2 = train_attnres_v2.remote()
        with open(os.path.join(out_dir, "train_v2_summary.json"), "w", encoding="utf-8") as f:
            json.dump(res_tr2, f, indent=2)
        print("TRAIN V2 DONE:", res_tr2["elapsed_sec"], "s | final:", res_tr2["loss_history"][-1])

    if step in ("eval_v2", "v2"):
        res_ad2 = run_eval.remote(mode="adapted", adapter_filename="attnres_qwen3_4b_v2.pt")
        with open(os.path.join(out_dir, "eval_adapted_v2.json"), "w", encoding="utf-8") as f:
            json.dump(res_ad2, f, indent=2)
        print("ADAPTED V2:", json.dumps(res_ad2, indent=2))
