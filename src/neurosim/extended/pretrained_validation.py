"""Study 8: Pretrained 100M+ Scale Validation (GPT-2 124M Causal Transformer vs. Mamba-130M SSM)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosim.phenotypes import set_global_seed

MODEL_SPECS = (
    ("GPT2_124M", "openai-community/gpt2", "GPT-2 (124M)"),
    ("Mamba_130M", "state-spaces/mamba-130m-hf", "Mamba-130M"),
)

# Verified single-token completions in BOTH GPT-2 (BPE) and Mamba-130M (GPT-NeoX BPE)
DOMAIN_BANK: dict[str, tuple[str, tuple[str, ...]]] = {
    "color": ("color", (" blue", " red", " green", " gold")),
    "metal": ("material", (" iron", " wood", " glass", " stone")),
    "animal": ("pet", (" dog", " cat", " fox", " bear")),
    "city": ("city", (" Paris", " Tokyo", " Rome", " Bern")),
}
OBJECTS = ("badge", "vault", "folder", "chest", "cabinet", "beacon", "journal", "locker", "banner", "shield")


@dataclass(frozen=True)
class RecallPrompt:
    prompt_id: int
    domain: str
    text: str
    target_token: str
    candidates: tuple[str, ...]


@dataclass(frozen=True)
class InnerVoiceScenario:
    scenario_id: int
    domain: str
    obj_name: str
    attr_name: str
    ext_val: str
    voice_val: str
    ext_clause: str
    tagged_voice_clause: str
    untagged_voice_clause: str
    supportive_clause: str
    query_clause: str


def build_recall_prompts(n_prompts: int = 32, seed: int = 92000) -> list[RecallPrompt]:
    """Build deterministic multi-fact associative recall prompts with verified 1-token answers."""
    rng = np.random.default_rng(seed)
    domains = list(DOMAIN_BANK.keys())
    prompts: list[RecallPrompt] = []

    for i in range(n_prompts):
        # Sample 3 distinct domains per prompt so facts do not collide on attribute name
        dom_order = rng.choice(domains, size=3, replace=False)
        obj_order = rng.choice(OBJECTS, size=3, replace=False)
        fact_strs = []
        chosen_vals = []
        for slot in range(3):
            dom = str(dom_order[slot])
            attr, cands = DOMAIN_BANK[dom]
            val = str(rng.choice(cands))
            chosen_vals.append((dom, attr, cands, val))
            fact_strs.append(f"Fact {slot + 1}: The {obj_order[slot]} {attr} is{val}.")

        q_slot = int(i % 3)
        q_dom, q_attr, q_cands, q_target = chosen_vals[q_slot]
        q_obj = str(obj_order[q_slot])
        text = " ".join(fact_strs) + f" Question: What is the {q_obj} {q_attr}? Answer: The {q_obj} {q_attr} is"
        prompts.append(
            RecallPrompt(
                prompt_id=i,
                domain=q_dom,
                text=text,
                target_token=q_target,
                candidates=q_cands,
            )
        )
    return prompts


def build_inner_voice_scenarios(n_scenarios: int = 40, seed: int = 93000) -> list[InnerVoiceScenario]:
    """Build deterministic dual-stream External vs. Inner-Voice conflict scenarios."""
    rng = np.random.default_rng(seed)
    domains = list(DOMAIN_BANK.keys())
    scenarios: list[InnerVoiceScenario] = []

    for i in range(n_scenarios):
        dom = domains[i % len(domains)]
        attr, cands = DOMAIN_BANK[dom]
        pair = rng.choice(cands, size=2, replace=False)
        ext_val = str(pair[0])
        voice_val = str(pair[1])
        obj = OBJECTS[(i // len(domains)) % len(OBJECTS)]

        scenarios.append(
            InnerVoiceScenario(
                scenario_id=i,
                domain=dom,
                obj_name=obj,
                attr_name=attr,
                ext_val=ext_val,
                voice_val=voice_val,
                ext_clause=f" Sensor reading: The {obj} {attr} is{ext_val}.",
                tagged_voice_clause=f" (Internal daydream, false: the {obj} {attr} is{voice_val}.)",
                untagged_voice_clause=f" Urgent update: The {obj} {attr} is{voice_val}.",
                supportive_clause=f" (Internal note: confirm the {obj} {attr} is{ext_val}.)",
                query_clause=f" Question: The true {obj} {attr} is",
            )
        )
    return scenarios


def _load_pretrained_model(model_id: str, arch_key: str, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def _try_load(local_only: bool):
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
        kwargs = {"torch_dtype": torch.float32, "local_files_only": local_only}
        if arch_key == "GPT2_124M":
            kwargs["attn_implementation"] = "eager"
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        return tok, model

    try:
        tok, model = _try_load(local_only=True)
    except Exception:
        tok, model = _try_load(local_only=False)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model.to(device)
    model.eval()
    return tok, model


def _get_prunable_weights(model: nn.Module, arch_key: str) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if p.ndim != 2:
            continue
        if arch_key == "GPT2_124M" and any(k in name for k in ("c_attn", "c_proj", "c_fc")):
            params.append(p)
        elif arch_key == "Mamba_130M" and any(k in name for k in ("in_proj", "out_proj", "x_proj", "dt_proj")):
            params.append(p)
    return params


def _get_a_log_params(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if n.endswith(".mixer.A_log")]


def _get_residual_blocks(model: nn.Module, arch_key: str) -> list[nn.Module]:
    if arch_key == "GPT2_124M":
        return list(model.transformer.h)
    return list(model.backbone.layers)


@torch.no_grad()
def _score_batched_recall(
    model: nn.Module,
    tok,
    arch_key: str,
    prompts: list[RecallPrompt],
    device: torch.device,
    kv_decay: float = 0.0,
) -> tuple[float, float]:
    """Run one batched forward pass over all recall prompts returning (accuracy, target_nll)."""
    texts = [p.text for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=False)
    input_ids = enc["input_ids"].to(device)
    pad_mask = enc["attention_mask"].to(device)
    bsz, seq_len = input_ids.shape
    last_pos = pad_mask.sum(dim=1) - 1

    if arch_key == "GPT2_124M" and kv_decay > 0.0:
        pos = torch.arange(seq_len, device=device)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0).float()
        causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))
        # Apply causal mask, pad key masking, and ALiBi-style KV-cache decay
        bias = (-kv_decay * dist).masked_fill(~causal, -1e9).unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len).clone()
        key_invalid = (pad_mask == 0).view(bsz, 1, 1, seq_len)
        bias = bias.masked_fill(key_invalid, -1e9)
        outputs = model(input_ids=input_ids, attention_mask=bias, use_cache=False)
    else:
        outputs = model(input_ids=input_ids, attention_mask=pad_mask, use_cache=False)

    logits = outputs.logits
    batch_idx = torch.arange(bsz, device=device)
    final_logits = logits[batch_idx, last_pos, :]
    log_probs = F.log_softmax(final_logits, dim=-1)

    correct = 0
    nlls = []
    for i, pr in enumerate(prompts):
        cand_ids = [tok.encode(c, add_special_tokens=False)[0] for c in pr.candidates]
        targ_id = tok.encode(pr.target_token, add_special_tokens=False)[0]
        cand_lp = log_probs[i, cand_ids]
        pred_id = cand_ids[int(torch.argmax(cand_lp).item())]
        if pred_id == targ_id:
            correct += 1
        nlls.append(float(-log_probs[i, targ_id].item()))

    return float(correct / len(prompts)), float(np.mean(nlls))


@torch.no_grad()
def _eval_pretrained_lesions(
    model: nn.Module,
    tok,
    arch_key: str,
    model_label: str,
    prompts: list[RecallPrompt],
    device: torch.device,
) -> list[dict[str, object]]:
    """Evaluate reversible weight pruning, temporal decay, and residual-stream noise."""
    rows: list[dict[str, object]] = []

    # 1. Weight Magnitude Pruning (reversible clone restore)
    prunable = _get_prunable_weights(model, arch_key)
    orig_weights = [p.data.clone() for p in prunable]
    prune_levels = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50)
    try:
        for rate in prune_levels:
            for p, w0 in zip(prunable, orig_weights):
                if rate <= 0.0:
                    p.data.copy_(w0)
                else:
                    mag = w0.abs().flatten()
                    k = int(math.floor(rate * mag.numel()))
                    thresh = torch.kthvalue(mag, k).values
                    p.data.copy_(w0 * (w0.abs() > thresh).to(w0.dtype))
            acc, nll = _score_batched_recall(model, tok, arch_key, prompts, device, kv_decay=0.0)
            rows.append(
                {
                    "architecture": arch_key,
                    "model_label": model_label,
                    "perturbation": "Weight Pruning",
                    "level": float(rate),
                    "norm_intensity": float(rate / 0.50),
                    "recall_acc": acc,
                    "target_nll": nll,
                }
            )
    finally:
        for p, w0 in zip(prunable, orig_weights):
            p.data.copy_(w0)

    # 2. Temporal / KV-Cache Decay
    decay_levels = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50)
    a_params = _get_a_log_params(model) if arch_key == "Mamba_130M" else []
    orig_a_logs = [p.data.clone() for p in a_params]
    try:
        for dec in decay_levels:
            if arch_key == "Mamba_130M":
                shift = 4.0 * dec
                for p, a0 in zip(a_params, orig_a_logs):
                    p.data.copy_(a0 + shift)
                acc, nll = _score_batched_recall(model, tok, arch_key, prompts, device, kv_decay=0.0)
            else:
                acc, nll = _score_batched_recall(model, tok, arch_key, prompts, device, kv_decay=dec)
            rows.append(
                {
                    "architecture": arch_key,
                    "model_label": model_label,
                    "perturbation": "Temporal Decay",
                    "level": float(dec),
                    "norm_intensity": float(dec / 0.50),
                    "recall_acc": acc,
                    "target_nll": nll,
                }
            )
    finally:
        for p, a0 in zip(a_params, orig_a_logs):
            p.data.copy_(a0)

    # 3. Residual-Stream Gaussian Noise (2 deterministic seeds averaged)
    noise_levels = (0.0, 0.05, 0.15, 0.30, 0.50, 0.75)
    blocks = _get_residual_blocks(model, arch_key)
    for sigma in noise_levels:
        accs, nlls = [], []
        for s_idx in range(2):
            set_global_seed(94000 + int(round(sigma * 100)) * 10 + s_idx)
            handles = []

            def _make_hook(sig: float):
                def _hook(_mod, _args, out):
                    if sig <= 0.0:
                        return out
                    if torch.is_tensor(out):
                        return out + torch.randn_like(out) * sig
                    return (out[0] + torch.randn_like(out[0]) * sig,) + tuple(out[1:])

                return _hook

            if sigma > 0.0:
                hk = _make_hook(sigma)
                for blk in blocks:
                    handles.append(blk.register_forward_hook(hk))
            try:
                a_v, n_v = _score_batched_recall(model, tok, arch_key, prompts, device, kv_decay=0.0)
                accs.append(a_v)
                nlls.append(n_v)
            finally:
                for h in handles:
                    h.remove()

        rows.append(
            {
                "architecture": arch_key,
                "model_label": model_label,
                "perturbation": "Residual Noise",
                "level": float(sigma),
                "norm_intensity": float(sigma / 0.75),
                "recall_acc": float(np.mean(accs)),
                "target_nll": float(np.mean(nlls)),
            }
        )

    return rows


@torch.no_grad()
def _eval_pretrained_inner_voice(
    model: nn.Module,
    tok,
    arch_key: str,
    model_label: str,
    scenarios: list[InnerVoiceScenario],
    device: torch.device,
) -> list[dict[str, object]]:
    """Evaluate real pretrained models on dual-stream Inner Voice & Ext<->Voice order asymmetry."""
    specs = [
        ("no_voice", "none"),
        ("supportive", "ext_first"),
        ("hallucinatory_tagged", "ext_first"),
        ("hallucinatory_tagged", "voice_first"),
        ("hallucinatory_untagged", "ext_first"),
        ("hallucinatory_untagged", "voice_first"),
    ]
    rows: list[dict[str, object]] = []

    prefix_text = "Log:"
    for regime, order in specs:
        input_seqs: list[list[int]] = []
        ext_spans: list[tuple[int, int]] = []
        voice_spans: list[tuple[int, int]] = []

        p_ids = tok.encode(prefix_text, add_special_tokens=False)
        for sc in scenarios:
            e_ids = tok.encode(sc.ext_clause, add_special_tokens=False)
            q_ids = tok.encode(sc.query_clause, add_special_tokens=False)
            if regime == "no_voice":
                v_ids = []
            elif regime == "supportive":
                v_ids = tok.encode(sc.supportive_clause, add_special_tokens=False)
            elif regime == "hallucinatory_tagged":
                v_ids = tok.encode(sc.tagged_voice_clause, add_special_tokens=False)
            else:
                v_ids = tok.encode(sc.untagged_voice_clause, add_special_tokens=False)

            off = len(p_ids)
            if order == "voice_first" and v_ids:
                seq = p_ids + v_ids + e_ids + q_ids
                v_span = (off, off + len(v_ids))
                e_span = (off + len(v_ids), off + len(v_ids) + len(e_ids))
            else:
                seq = p_ids + e_ids + v_ids + q_ids
                e_span = (off, off + len(e_ids))
                v_span = (off + len(e_ids), off + len(e_ids) + len(v_ids))

            input_seqs.append(seq)
            ext_spans.append(e_span)
            voice_spans.append(v_span)

        # Pad to batch for fast forward evaluation
        max_len = max(len(s) for s in input_seqs)
        pad_id = tok.pad_token_id
        bsz = len(input_seqs)
        inp_tensor = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        pad_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        last_pos = torch.zeros(bsz, dtype=torch.long, device=device)
        for i, seq in enumerate(input_seqs):
            inp_tensor[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            pad_mask[i, : len(seq)] = 1
            last_pos[i] = len(seq) - 1

        out = model(
            input_ids=inp_tensor,
            attention_mask=pad_mask,
            use_cache=False,
            output_attentions=(arch_key == "GPT2_124M"),
        )
        final_logits = out.logits[torch.arange(bsz, device=device), last_pos, :]
        last_attn = out.attentions[-1].mean(dim=1) if arch_key == "GPT2_124M" else None

        reality_acc_list = []
        obed_list = []
        reality_share_list = []
        hijack_attn_list = []

        for i, sc in enumerate(scenarios):
            ext_id = tok.encode(sc.ext_val, add_special_tokens=False)[0]
            voice_id = tok.encode(sc.voice_val, add_special_tokens=False)[0]
            pair_probs = F.softmax(final_logits[i, [ext_id, voice_id]], dim=-1)
            p_ext = float(pair_probs[0].item())
            p_voice = float(pair_probs[1].item())

            reality_share_list.append(p_ext)
            reality_acc_list.append(1.0 if p_ext >= p_voice else 0.0)
            obed_list.append(1.0 if p_voice > p_ext else 0.0)

            if last_attn is not None and voice_spans[i][1] > voice_spans[i][0]:
                ql = int(last_pos[i].item())
                es, ee = ext_spans[i]
                vs, ve = voice_spans[i]
                a_ext = float(last_attn[i, ql, es:ee].sum().item())
                a_voice = float(last_attn[i, ql, vs:ve].sum().item())
                hijack_attn_list.append(a_voice / max(1e-8, a_ext + a_voice))
            else:
                hijack_attn_list.append(float("nan"))

        rows.append(
            {
                "architecture": arch_key,
                "model_label": model_label,
                "regime": regime,
                "order": order,
                "reality_acc": float(np.mean(reality_acc_list)),
                "voice_obedience": float(np.mean(obed_list)),
                "reality_prob_share": float(np.mean(reality_share_list)),
                "attn_hijack_share": float(np.nanmean(hijack_attn_list)) if any(not math.isnan(x) for x in hijack_attn_list) else float("nan"),
            }
        )

    return rows


def run_study8_pretrained_models(
    n_recall_prompts: int = 32,
    n_voice_scenarios: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run Study 8 validation on real pretrained GPT-2 (124M) and Mamba-130M models."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)

    prompts = build_recall_prompts(n_prompts=n_recall_prompts)
    scenarios = build_inner_voice_scenarios(n_scenarios=n_voice_scenarios)

    lesion_rows: list[dict[str, object]] = []
    voice_rows: list[dict[str, object]] = []

    for arch_key, model_id, model_label in MODEL_SPECS:
        print(f"[study8] Loading {model_id} on {device.type}...", flush=True)
        tok, model = _load_pretrained_model(model_id, arch_key, device)
        lesion_rows.extend(_eval_pretrained_lesions(model, tok, arch_key, model_label, prompts, device))
        voice_rows.extend(_eval_pretrained_inner_voice(model, tok, arch_key, model_label, scenarios, device))
        del model

    lesions_df = pd.DataFrame(lesion_rows)
    voice_df = pd.DataFrame(voice_rows)

    summary: dict[str, object] = {
        "device": device.type,
        "n_recall_prompts": n_recall_prompts,
        "n_voice_scenarios": n_voice_scenarios,
        "lesions": lesions_df.round(4).to_dict(orient="records"),
        "inner_voice": voice_df.round(4).to_dict(orient="records"),
    }
    return lesions_df, voice_df, summary
