# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Versioned structural & quantized Checkpoint persistence (`omnispeed_meta.json` `schema_version=1`).

Layer L4 (`omnispeed.checkpoint`): depends on `core`, `backbones`, `compressors`, `recipe`, and `runtime`.
Guarantees:
1. Hardware-neutral pre-fusion Canonical `W4G128 (qweight, scales, bias, input_scale_inv)` safetensors
   sidecar + cold reload automatic target-GPU repacking + `export_compressed_tensors` (`vLLM / SGLang`);
2. `MWOP` channel permutation persistence with `perm_sha256` idempotency (`0` double-permutations on reload);
3. `LowRankFFN` SVD max-abs positive sign canonicalization + `meta` empty-shell `init_mode="empty"` zero-SVD reload.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import hashlib
import json
from os import PathLike
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch import nn

from omnispeed.backbones import unwrap_model
from omnispeed.backbones.projection import FusedProjection
from omnispeed.core.quant_format import CanonicalInt4Weight
from omnispeed.core.types import ConfigValidationError
from omnispeed.recipe import dump_recipe
from omnispeed.runtime import Runtime, apply

OMNISPEED_META_FILENAME = "omnispeed_meta.json"
OMNISPEED_SIDECAR_SAFETENSORS = "omnispeed_sidecar.safetensors"
OMNISPEED_SIDECAR_PT = "omnispeed_sidecar.pt"
OMNISPEED_BASE_SAFETENSORS = "omnispeed_base.safetensors"
OMNISPEED_BASE_PT = "omnispeed_base.pt"
CHECKPOINT_SCHEMA_VERSION = 1

_DTYPE_BY_STR: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _perm_sha256(perm: list[int] | tuple[int, ...]) -> str:
    payload = ",".join(str(int(x)) for x in perm).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _save_tensor_dict(tensors: dict[str, torch.Tensor], sf_path: Path, pt_path: Path) -> str:
    clean: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for k, v in tensors.items():
        t_cpu = v.detach().cpu().contiguous()  # check_public: allow-cold-sync
        ptr = int(t_cpu.untyped_storage().data_ptr()) if t_cpu.numel() > 0 else 0
        if ptr != 0 and ptr in seen_ptrs:
            t_cpu = t_cpu.clone()
        elif ptr != 0:
            seen_ptrs.add(ptr)
        clean[k] = t_cpu
    try:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        save_file(clean, str(sf_path))
        return sf_path.name
    except ImportError:
        torch.save(clean, pt_path)
        return pt_path.name


def _load_tensor_dict(directory: Path, filename: str, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    fpath = directory / filename
    if not fpath.is_file():
        raise ConfigValidationError(f"Missing checkpoint tensor file: {fpath}")
    dev_str = str(device)
    if fpath.suffix == ".safetensors":
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        return dict(load_file(str(fpath), device=dev_str))
    loaded = torch.load(fpath, map_location=device, weights_only=True)
    return dict(loaded)


def _load_filtered_base_dir(
    b_dir: Path,
    *,
    skip_key_fn: Callable[[str], bool],
    device: torch.device,
    target_dt: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Stream unreplaced base weights from single-file or sharded HF/OmniSpeed checkpoints onto `device`."""
    out: dict[str, torch.Tensor] = {}
    dev_str = str(device)
    for cand_bf in ("model.safetensors", OMNISPEED_BASE_SAFETENSORS, "pytorch_model.bin", OMNISPEED_BASE_PT):
        if (b_dir / cand_bf).is_file():
            fpath = b_dir / cand_bf
            if fpath.suffix == ".safetensors":
                from safetensors import safe_open  # type: ignore[import-not-found]

                with safe_open(str(fpath), framework="pt", device=dev_str) as f_sf:
                    for k in f_sf.keys():
                        if skip_key_fn(k):
                            continue
                        t = f_sf.get_tensor(k)
                        out[k] = t.to(device=device, dtype=target_dt) if t.is_floating_point() else t.to(device=device)
            else:
                b_sd = _load_tensor_dict(b_dir, cand_bf, device="cpu")
                for k, t in b_sd.items():
                    if skip_key_fn(k):
                        continue
                    out[k] = t.to(device=device, dtype=target_dt) if t.is_floating_point() else t.to(device=device)
            return out

    for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        idx_file = b_dir / idx_name
        if not idx_file.is_file():
            continue
        w_map: Mapping[str, str] = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map") or {}
        by_shard: dict[str, list[str]] = {}
        for k, shard_fn in w_map.items():
            if not skip_key_fn(k):
                by_shard.setdefault(str(shard_fn), []).append(k)
        for shard_fn, keys in by_shard.items():
            s_path = b_dir / shard_fn
            if s_path.suffix == ".safetensors":
                from safetensors import safe_open  # type: ignore[import-not-found]

                with safe_open(str(s_path), framework="pt", device=dev_str) as f_sf:
                    for k in keys:
                        t = f_sf.get_tensor(k)
                        out[k] = t.to(device=device, dtype=target_dt) if t.is_floating_point() else t.to(device=device)
            else:
                sh_sd = _load_tensor_dict(b_dir, shard_fn, device="cpu")
                for k in keys:
                    if k in sh_sd:
                        t = sh_sd[k]
                        out[k] = t.to(device=device, dtype=target_dt) if t.is_floating_point() else t.to(device=device)
        return out
    return out


def _find_module_attr_path(root: nn.Module, target: nn.Module) -> str | None:
    for name, mod in root.named_modules():
        if mod is target:
            return name
    return None


@torch.no_grad()
def save_compressed(
    model: nn.Module,
    runtime: Runtime,
    save_dir: str | PathLike[str],
    *,
    save_base_weights: bool = True,
    export_unpermuted: bool = False,
) -> Path:
    """Persist mounted `model + runtime` into a self-contained versioned OmniSpeed checkpoint directory."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = unwrap_model(model)
    p_state = runtime._prepared_state
    spec = runtime.plan.spec

    # Recover original split projection module paths even when Stage-40 `FusedProjection` is mounted:
    orig_mp_mods: Mapping[str, nn.Module] = p_state.artifacts.get("_stage40_orig_mp_mod", {})
    proj_mod_paths: dict[str, str] = {}
    for p_key, mp in p_state.projections.items():
        raw_m = orig_mp_mods.get(p_key, mp.raw_module)
        base_m = getattr(raw_m, "base_layer", raw_m)
        m_path = _find_module_attr_path(unwrapped, mp.module) or _find_module_attr_path(unwrapped, base_m)
        if m_path is not None:
            proj_mod_paths[p_key] = m_path

    sidecar_tensors: dict[str, torch.Tensor] = {}
    quant_meta: dict[str, dict[str, Any]] = {}
    quant_skip_param_names: set[str] = set()

    for key, val in sorted(
        ((k, v) for k, v in p_state.artifacts.items() if isinstance(k, tuple) and len(k) == 2 and k[0] == "_canon_w4"),
        key=lambda item: str(item[0][1]),
    ):
        p_key = str(key[1])
        canon, scheme, inv_sc, em_fp8 = val
        assert isinstance(canon, CanonicalInt4Weight)
        sidecar_tensors[f"quant.{p_key}.qweight"] = canon.qweight
        sidecar_tensors[f"quant.{p_key}.scales"] = canon.scales
        has_bias = isinstance(canon.bias, torch.Tensor)
        if has_bias and canon.bias is not None:
            sidecar_tensors[f"quant.{p_key}.bias"] = canon.bias
        has_inv = isinstance(inv_sc, torch.Tensor)
        if has_inv and inv_sc is not None:
            sidecar_tensors[f"quant.{p_key}.input_scale_inv"] = inv_sc
        mod_path = proj_mod_paths.get(p_key)
        if mod_path:
            quant_skip_param_names.add(f"{mod_path}.weight")
            if has_bias:
                quant_skip_param_names.add(f"{mod_path}.bias")
        quant_meta[p_key] = {
            "scheme": str(scheme),
            "out_features": int(canon.out_features),
            "in_features": int(canon.in_features),
            "group_size": int(canon.group_size),
            "emulate_fp8": bool(em_fp8),
            "has_bias": has_bias,
            "has_input_scale_inv": has_inv,
            "module_path": mod_path,
        }

    low_rank_meta: dict[str, dict[str, Any]] = {}
    low_rank_branches_meta: list[dict[str, Any]] = []
    replaced_mlp_prefixes: list[str] = []
    op_items: list[tuple[str, int | None, Any]] = (
        [(s_n, c_i, op_r) for (s_n, c_i), op_r in sorted(p_state.operators_by_comp.items())]
        if getattr(p_state, "operators_by_comp", None)
        else [(s_n, None, op_r) for s_n, op_r in sorted(p_state.operators.items())]
    )
    site_branch_counts: dict[str, int] = {}
    for s_name, _, op_reg in op_items:
        if op_reg.role == "ffn":
            site_branch_counts[s_name] = site_branch_counts.get(s_name, 0) + 1

    for s_name, comp_idx, op_reg in op_items:
        if op_reg.role != "ffn":
            continue
        branch = op_reg.module
        lr_sd = branch.state_dict()
        saved_lr_keys: list[str] = []
        multi_branch = site_branch_counts.get(s_name, 0) > 1 and comp_idx is not None
        key_pfx = f"low_rank.{s_name}.comp{comp_idx}." if multi_branch else f"low_rank.{s_name}."
        for k_sd, t_sd in lr_sd.items():
            # Skip factor weights that are ALREADY stored in `quant.{s_name}.*` canonical W4G128:
            sub_proj_key = f"{s_name}.{k_sd[:-len('.weight')]}" if k_sd.endswith(".weight") else ""
            if not multi_branch and sub_proj_key in quant_meta:
                continue
            full_k = f"{key_pfx}{k_sd}"
            sidecar_tensors[full_k] = t_sd
            saved_lr_keys.append(k_sd)
        mlp_prefix = ""
        if op_reg.is_full_replace and op_reg.owner is not None and op_reg.attr:
            owner_p = _find_module_attr_path(unwrapped, op_reg.owner)
            mlp_prefix = f"{owner_p}.{op_reg.attr}." if owner_p else f"{op_reg.attr}."
            replaced_mlp_prefixes.append(mlp_prefix)
        entry_meta = {
            "site": s_name,
            "compressor_idx": comp_idx,
            "key_prefix": key_pfx,
            "rank": int(getattr(branch, "rank", 0)),
            "factor_mode": str(getattr(branch, "factor_mode", "per_proj")),
            "is_full_replace": bool(op_reg.is_full_replace),
            "mlp_prefix": mlp_prefix,
            "saved_keys": saved_lr_keys,
        }
        low_rank_branches_meta.append(entry_meta)
        if s_name not in low_rank_meta:
            low_rank_meta[s_name] = {
                "rank": entry_meta["rank"],
                "factor_mode": entry_meta["factor_mode"],
                "is_full_replace": entry_meta["is_full_replace"],
                "mlp_prefix": mlp_prefix,
                "saved_keys": saved_lr_keys,
            }

    mwop_meta: dict[str, dict[str, Any]] = {}
    if export_unpermuted and quant_meta:
        for raw_k, _ in p_state.artifacts.items():
            if not (isinstance(raw_k, tuple) and len(raw_k) == 2):
                continue
            tag, f_site = raw_k
            if tag == "_ffn_perm_fwd" and any(qk.startswith(f"{f_site}.") for qk in quant_meta):
                raise ConfigValidationError(
                    f"export_unpermuted=True is incompatible with co-quantized MWOP layer {f_site!r} "
                    "(groupwise W4G128 scales depend on permuted channel order)."
                )
    for key, perm_val in sorted(
        ((k, v) for k, v in p_state.artifacts.items() if isinstance(k, tuple) and len(k) == 2 and k[0] == "_ffn_perm_fwd"),
        key=lambda item: str(item[0][1]),
    ):
        f_site = str(key[1])
        perm_list = [int(x) for x in perm_val]
        inv_list = [int(x) for x in p_state.artifacts.get(("_ffn_perm_inv", f_site), ())]
        if not export_unpermuted:
            mwop_meta[f_site] = {
                "perm": perm_list,
                "inv": inv_list,
                "perm_sha256": _perm_sha256(perm_list),
            }

    # Preserve small non-persistent rotary `inv_freq` buffers with exact dtype & values:
    for m_name, sub_m in unwrapped.named_modules():
        non_persist = getattr(sub_m, "_non_persistent_buffers_set", set())
        for b_name in sorted(non_persist):
            b_val = sub_m._buffers.get(b_name)
            if isinstance(b_val, torch.Tensor) and 0 < b_val.numel() <= 8192 and "inv_freq" in b_name:
                b_key = f"{m_name}.{b_name}" if m_name else b_name
                sidecar_tensors[f"nonpersist_buf.{b_key}"] = b_val.detach().clone()

    sidecar_file: str | None = None
    if sidecar_tensors:
        sidecar_file = _save_tensor_dict(
            sidecar_tensors, out_dir / OMNISPEED_SIDECAR_SAFETENSORS, out_dir / OMNISPEED_SIDECAR_PT
        )

    base_file: str | None = None
    ref_dtype = "bfloat16"
    for p in unwrapped.parameters():
        if p.numel() > 0 and p.is_floating_point():
            ref_dtype = str(p.dtype).replace("torch.", "")
            break

    if save_base_weights:
        # Temporarily restore Stage-40 fused split modules on a clean state_dict snapshot:
        base_sd: dict[str, torch.Tensor] = {}
        fused_prefixes = tuple(
            f"{m_n}." for m_n, m_v in unwrapped.named_modules(remove_duplicate=False) if m_n and isinstance(m_v, FusedProjection)
        )
        for name, param in unwrapped.state_dict().items():
            if "._fused." in name or (fused_prefixes and any(name.startswith(fp) for fp in fused_prefixes if fp)):
                continue
            if name in quant_skip_param_names:
                continue
            if any(name.startswith(pfx) for pfx in replaced_mlp_prefixes):
                continue
            if param.numel() == 0:
                continue
            base_sd[name] = param.detach().clone()

        # Also include any non-quantized split weights that Stage-40 offloaded to CPU (`rt._stage40_offloaded`):
        offloaded_by_mod = {id(m_mod): (sw, sb) for m_mod, sw, sb in runtime._stage40_offloaded}
        for p_key, orig_m in orig_mp_mods.items():
            if p_key in quant_meta:
                continue
            m_path = _find_module_attr_path(unwrapped, orig_m) or proj_mod_paths.get(p_key)
            if not m_path:
                continue
            if id(orig_m) in offloaded_by_mod:
                sw, sb = offloaded_by_mod[id(orig_m)]
                base_sd[f"{m_path}.weight"] = sw.detach().clone()
                if sb is not None:
                    base_sd[f"{m_path}.bias"] = sb.detach().clone()
            elif isinstance(getattr(orig_m, "weight", None), torch.Tensor) and orig_m.weight.numel() > 0:
                base_sd[f"{m_path}.weight"] = orig_m.weight.detach().clone()
                if isinstance(getattr(orig_m, "bias", None), torch.Tensor) and orig_m.bias.numel() > 0:
                    base_sd[f"{m_path}.bias"] = orig_m.bias.detach().clone()

        if export_unpermuted:
            for raw_k, inv_val in p_state.artifacts.items():
                if not (isinstance(raw_k, tuple) and len(raw_k) == 2):
                    continue
                tag, f_site = raw_k
                if tag != "_ffn_perm_inv":
                    continue
                inv_idx = torch.tensor([int(x) for x in inv_val], dtype=torch.int64)
                for sfx, dim in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
                    mp_p = proj_mod_paths.get(f"{f_site}.{sfx}")
                    w_k = f"{mp_p}.weight" if mp_p else ""
                    if w_k in base_sd:
                        base_sd[w_k] = base_sd[w_k].index_select(dim, inv_idx.to(base_sd[w_k].device)).contiguous()
                    b_k = f"{mp_p}.bias" if mp_p else ""
                    if dim == 0 and b_k in base_sd:
                        base_sd[b_k] = base_sd[b_k].index_select(0, inv_idx.to(base_sd[b_k].device)).contiguous()

        base_file = _save_tensor_dict(base_sd, out_dir / OMNISPEED_BASE_SAFETENSORS, out_dir / OMNISPEED_BASE_PT)

    cfg_obj = getattr(unwrapped, "config", None)
    if cfg_obj is not None:
        if hasattr(cfg_obj, "save_pretrained"):
            cfg_obj.save_pretrained(str(out_dir))
        elif hasattr(cfg_obj, "__dict__"):
            serializable_cfg = {
                k: (list(v) if isinstance(v, tuple) else v)
                for k, v in vars(cfg_obj).items()
                if not k.startswith("_") and isinstance(v, (int, float, str, bool, list, tuple, dict, type(None)))
            }
            (out_dir / "config.json").write_text(json.dumps(serializable_cfg, indent=2, sort_keys=True), encoding="utf-8")

    recipe_dumped = dump_recipe(runtime._compressors)
    reload_recipe: list[dict[str, Any]] = []
    for entry in recipe_dumped:
        e_copy = dict(entry)
        if e_copy.get("method") == "low_rank_ffn":
            e_copy["init_mode"] = "empty"
        reload_recipe.append(e_copy)

    from omnispeed.core.modality import registered_custom_modalities

    meta_doc = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_type": spec.model_type,
        "architectures": list(spec.architectures),
        "default_dtype": ref_dtype,
        "custom_modalities": registered_custom_modalities(),
        "runtime_options": {
            "cache_mode": runtime.cache_mode,
            "max_cache_len": runtime.max_cache_len,
            "decode_graph": runtime.decode_graph,
            "fuse_projections": runtime.fuse_projections,
            "llm_layout": runtime.llm_layout,
        },
        "recipe": reload_recipe,
        "sidecar_file": sidecar_file,
        "base_weights_file": base_file,
        "quantized_projections": quant_meta,
        "low_rank_sites": low_rank_meta,
        "low_rank_branches": low_rank_branches_meta,
        "mwop_permutations": mwop_meta,
    }
    (out_dir / OMNISPEED_META_FILENAME).write_text(json.dumps(meta_doc, indent=2, sort_keys=True), encoding="utf-8")
    return out_dir


@torch.no_grad()
def load_compressed(
    ckpt_dir: str | PathLike[str],
    *,
    model_or_cls: nn.Module | type[nn.Module] | Callable[[], nn.Module] | None = None,
    base_model_path: str | PathLike[str] | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    **apply_overrides: Any,
) -> tuple[nn.Module, Runtime]:
    """Cold-reload a compressed model + mounted `Runtime` with zero SVD and idempotent `MWOP` / `W4G128`."""
    in_dir = Path(ckpt_dir)
    meta_path = in_dir / OMNISPEED_META_FILENAME
    if not meta_path.is_file():
        raise ConfigValidationError(f"Missing {OMNISPEED_META_FILENAME} in {in_dir}.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ver = int(meta.get("schema_version", -1))
    if ver != CHECKPOINT_SCHEMA_VERSION:
        raise ConfigValidationError(
            f"Unsupported checkpoint schema_version={ver}; expected {CHECKPOINT_SCHEMA_VERSION}."
        )

    target_dev = torch.device(device)
    target_dt = dtype or _DTYPE_BY_STR.get(str(meta.get("default_dtype", "bfloat16")), torch.bfloat16)

    base_file = meta.get("base_weights_file")
    quant_mod_paths = {
        str(qinfo.get("module_path"))
        for qinfo in (meta.get("quantized_projections") or {}).values()
        if qinfo.get("module_path")
    }
    lr_full_prefixes = tuple(
        str(s_info.get("mlp_prefix") or f"layers.{s_k.split('.')[2]}.mlp.")
        for s_k, s_info in (meta.get("low_rank_sites") or {}).items()
        if s_info.get("is_full_replace")
    )

    if isinstance(model_or_cls, nn.Module):
        model = model_or_cls
    elif callable(model_or_cls):
        cfg_file = in_dir / "config.json"
        if not base_file and base_model_path is None:
            raise ConfigValidationError(
                "Checkpoint saved with save_base_weights=False requires `base_model_path=...` or a pre-loaded `nn.Module`."
            )
        with torch.device("meta"):
            if isinstance(model_or_cls, type) and issubclass(model_or_cls, nn.Module) and cfg_file.is_file():
                cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
                if hasattr(model_or_cls, "from_config") or hasattr(model_or_cls, "_from_config"):
                    import transformers  # check_public: allow-lazy-hf

                    cfg_src_c = str(base_model_path) if base_model_path is not None else str(in_dir)
                    auto_cfg = transformers.AutoConfig.from_pretrained(cfg_src_c)
                    model = model_or_cls._from_config(auto_cfg) if hasattr(model_or_cls, "_from_config") else model_or_cls.from_config(auto_cfg)
                elif meta.get("model_type") == "tiny_llm":
                    from omnispeed.backbones.tiny_llm import TinyLLMConfig

                    valid_fields = {k: v for k, v in cfg_data.items() if k in TinyLLMConfig.__dataclass_fields__}
                    if "mlp_only_layers" in valid_fields:
                        valid_fields["mlp_only_layers"] = tuple(valid_fields["mlp_only_layers"])
                    model = model_or_cls(TinyLLMConfig(**valid_fields))  # type: ignore[call-arg]
                else:
                    model = model_or_cls()
            else:
                model = model_or_cls()
    else:
        cfg_src = str(base_model_path) if base_model_path is not None else str(in_dir)
        if not base_file and base_model_path is None:
            raise ConfigValidationError(
                "Checkpoint saved with save_base_weights=False requires `base_model_path=...` or a pre-loaded `nn.Module`."
            )
        if meta.get("model_type") == "llava_qwen":
            raise ConfigValidationError(
                "For LLaVA-OneVision ('llava_qwen'), construct an empty shell via "
                "`omnispeed.integrations.llava_next.instantiate_empty_llava_onevision` (or load via `load_llava_onevision_model`) "
                "and pass `model_or_cls=model` to `omnispeed.load_compressed(...)`."
            )
        else:
            import transformers  # check_public: allow-lazy-hf

            auto_cfg = transformers.AutoConfig.from_pretrained(cfg_src)
            archs = meta.get("architectures") or getattr(auto_cfg, "architectures", None) or ()
            cls_hf = getattr(transformers, archs[0]) if (archs and hasattr(transformers, archs[0])) else transformers.AutoModelForCausalLM
            with torch.device("meta"):
                model = cls_hf._from_config(auto_cfg) if hasattr(cls_hf, "_from_config") else cls_hf.from_config(auto_cfg)

    def _skip_replaced_key(k: str) -> bool:
        return any(k.startswith(f"{qp}.") for qp in quant_mod_paths) or any(k.startswith(lp) for lp in lr_full_prefixes)

    unwrapped = unwrap_model(model)
    if base_file:
        cast_base = _load_filtered_base_dir(in_dir, skip_key_fn=_skip_replaced_key, device=target_dev, target_dt=target_dt)
        unwrapped.load_state_dict(cast_base, strict=False, assign=True)
    elif base_model_path is not None and any(p.device.type == "meta" for p in unwrapped.parameters()):
        cast_b = _load_filtered_base_dir(Path(base_model_path), skip_key_fn=_skip_replaced_key, device=target_dev, target_dt=target_dt)
        if cast_b:
            unwrapped.load_state_dict(cast_b, strict=False, assign=True)

    if hasattr(unwrapped, "tie_weights"):
        if bool(getattr(getattr(unwrapped, "config", None), "tie_word_embeddings", False)):
            unwrapped.tie_weights()
        else:
            try:
                unwrapped.tie_weights()
            except (AttributeError, NotImplementedError, TypeError):
                pass

    for m_name, sub_m in unwrapped.named_modules():
        is_replaced_mod = m_name in quant_mod_paths or any(f"{m_name}.".startswith(lp) or f"{m_name}.".endswith(f".{lp}") for lp in lr_full_prefixes)
        for p_n, p_v in list(sub_m._parameters.items()):
            if p_v is not None and p_v.device.type == "meta":
                eff_p_dt = target_dt if p_v.is_floating_point() else p_v.dtype
                if is_replaced_mod:
                    sub_m._parameters[p_n] = nn.Parameter(
                        torch.empty(0, dtype=eff_p_dt, device=target_dev), requires_grad=False
                    )
                else:
                    full_p_name = f"{m_name}.{p_n}" if m_name else p_n
                    raise ConfigValidationError(
                        f"Missing base weight parameter {full_p_name!r} during load_compressed; verify base_model_path / checkpoint integrity."
                    )
        for b_n, b_v in list(sub_m._buffers.items()):
            if b_v is not None and b_v.device.type == "meta":
                sub_m._buffers[b_n] = torch.zeros(b_v.shape, dtype=b_v.dtype, device=target_dev)

    # Recompute non-persistent rotary `inv_freq` buffers if zeroed from `meta`:
    for sub_m in unwrapped.modules():
        if hasattr(sub_m, "inv_freq") and isinstance(sub_m.inv_freq, torch.Tensor) and float(sub_m.inv_freq.abs().sum().cpu()) == 0.0:  # check_public: allow-cold-sync
            dim_r = int(sub_m.inv_freq.numel()) * 2
            theta = float(getattr(getattr(unwrapped, "config", None), "rope_theta", 10000.0))
            inv_f = 1.0 / (theta ** (torch.arange(0, dim_r, 2, dtype=torch.float32, device=target_dev) / max(1, dim_r)))
            sub_m.inv_freq = inv_f

    sidecar_sd: dict[str, torch.Tensor] = {}
    if meta.get("sidecar_file"):
        sidecar_sd = _load_tensor_dict(in_dir, str(meta["sidecar_file"]), device=target_dev)

    # Restore exact saved non-persistent rotary `inv_freq` buffers (preserving exact dtype & values):
    mods_by_name = dict(unwrapped.named_modules())
    for k_s, v_s in sidecar_sd.items():
        if k_s.startswith("nonpersist_buf."):
            b_full = k_s[len("nonpersist_buf.") :]
            m_part, _, b_part = b_full.rpartition(".")
            owner_m = mods_by_name.get(m_part)
            if owner_m is not None and b_part in owner_m._buffers:
                owner_m._buffers[b_part] = v_s.to(device=target_dev).contiguous()

    cal_artifacts: dict[Any, Any] = {}
    base_from_ckpt = bool(base_file)
    for f_site, p_info in (meta.get("mwop_permutations") or {}).items():
        perm_list = [int(x) for x in p_info["perm"]]
        exp_hash = str(p_info["perm_sha256"])
        act_hash = _perm_sha256(perm_list)
        if act_hash != exp_hash:
            raise ConfigValidationError(
                f"Corrupted MWOP permutation checksum at {f_site!r}: expected {exp_hash}, got {act_hash}."
            )
        if base_from_ckpt:
            cal_artifacts[("_ffn_perm_preapplied", str(f_site))] = perm_list
        else:
            cal_artifacts[("_ffn_perm_force", str(f_site))] = perm_list

    quantized_projs = meta.get("quantized_projections") or {}
    if quantized_projs:
        from omnispeed.compressors.ops_quant import ensure_builtin_w4_backends

        ensure_builtin_w4_backends()
    for p_key, q_info in quantized_projs.items():
        qw = sidecar_sd[f"quant.{p_key}.qweight"].to(device=target_dev, dtype=torch.int32).contiguous()
        sc_raw = sidecar_sd[f"quant.{p_key}.scales"]
        sc = sc_raw.to(device=target_dev, dtype=sc_raw.dtype if sc_raw.is_floating_point() else torch.bfloat16).contiguous()
        b_t = (
            sidecar_sd[f"quant.{p_key}.bias"].to(device=target_dev, dtype=target_dt).contiguous()
            if q_info.get("has_bias") and f"quant.{p_key}.bias" in sidecar_sd
            else None
        )
        inv_t = (
            sidecar_sd[f"quant.{p_key}.input_scale_inv"].to(device=target_dev, dtype=target_dt).contiguous()
            if q_info.get("has_input_scale_inv") and f"quant.{p_key}.input_scale_inv" in sidecar_sd
            else None
        )
        canon = CanonicalInt4Weight(
            qweight=qw,
            scales=sc,
            bias=b_t,
            out_features=int(q_info["out_features"]),
            in_features=int(q_info["in_features"]),
            group_size=int(q_info["group_size"]),
        )
        cal_artifacts[("_canon_w4", str(p_key))] = (
            canon,
            str(q_info["scheme"]),
            inv_t,
            bool(q_info.get("emulate_fp8", False)),
        )

    branches_meta = meta.get("low_rank_branches")
    if isinstance(branches_meta, list) and branches_meta:
        for b_info in branches_meta:
            s_name = str(b_info["site"])
            c_idx = b_info.get("compressor_idx")
            pfx = str(b_info.get("key_prefix") or f"low_rank.{s_name}.")
            lr_sub: dict[str, torch.Tensor] = {}
            for k_s, v_s in sidecar_sd.items():
                if k_s.startswith(pfx):
                    lr_sub[k_s[len(pfx) :]] = v_s.to(device=target_dev, dtype=target_dt).contiguous()
            if lr_sub or b_info.get("saved_keys") == []:
                if c_idx is not None:
                    cal_artifacts[("_preloaded_low_rank_sd", s_name, int(c_idx))] = lr_sub
                if ("_preloaded_low_rank_sd", s_name) not in cal_artifacts:
                    cal_artifacts[("_preloaded_low_rank_sd", s_name)] = lr_sub
    else:
        for s_name, lr_info in (meta.get("low_rank_sites") or {}).items():
            lr_sub = {}
            pfx = f"low_rank.{s_name}."
            for k_s, v_s in sidecar_sd.items():
                if k_s.startswith(pfx):
                    lr_sub[k_s[len(pfx) :]] = v_s.to(device=target_dev, dtype=target_dt).contiguous()
            if lr_sub or lr_info.get("saved_keys") == []:
                cal_artifacts[("_preloaded_low_rank_sd", str(s_name))] = lr_sub

    custom_mods = meta.get("custom_modalities")
    if isinstance(custom_mods, Mapping):
        from omnispeed.core.modality import register_modality

        for m_name, m_code in sorted(custom_mods.items(), key=lambda kv: int(kv[1])):
            register_modality(str(m_name), code=int(m_code))

    rt_opts = dict(meta.get("runtime_options") or {})
    rt_opts.update(apply_overrides)
    model.eval()
    rt = apply(model, meta.get("recipe", []), _calibration_artifacts=cal_artifacts, **rt_opts)
    return model, rt


@torch.no_grad()
def export_compressed_tensors(
    model: nn.Module,
    runtime: Runtime,
    export_dir: str | PathLike[str],
) -> Path:
    """Export standard HF `compressed-tensors` (`pack-quantized` symmetric INT4 G128) for `vLLM / SGLang`."""
    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = unwrap_model(model)
    p_state = runtime._prepared_state
    orig_mp_mods: Mapping[str, nn.Module] = p_state.artifacts.get("_stage40_orig_mp_mod", {})

    if any(op_r.role == "ffn" and op_r.is_full_replace for op_r in p_state.operators.values()):
        raise ConfigValidationError(
            "export_compressed_tensors targets standard HF Dense/Quantized architectures for vLLM/SGLang; "
            "use omnispeed.save_compressed() for custom LowRankSwiGLUBranch architectures."
        )
    dropped_by_ffn_phase: dict[str, dict[str, set[int]]] = {}
    for p_ent in runtime.plan.entries:
        b_e = p_ent.binding
        if b_e.mode == "read_only":
            continue
        is_static_all_ffn_ch_skip = bool(b_e.static_actions) and all(
            getattr(sa, "region", None) is not None
            and sa.region.target == "ffn"
            and (sa.region.token_scope or "all") == "all"
            and sa.region.channel_axis == "ffn_channel"
            and sa.region.channels != "all"
            for sa in b_e.static_actions
        )
        is_weight_quant = bool(b_e.static_actions) and all(
            getattr(sa, "target_kind", None) == "weight" for sa in b_e.static_actions
        )
        if not (is_static_all_ffn_ch_skip or is_weight_quant):
            raise ConfigValidationError(
                f"export_compressed_tensors cannot serialize runtime dynamic/structural action at {b_e.site!r} for vLLM/SGLang; "
                "use omnispeed.save_compressed() instead."
            )
        if is_static_all_ffn_ch_skip:
            ph_map = dropped_by_ffn_phase.setdefault(b_e.site, {"prefill": set(), "decode": set()})
            for ph_n in ("prefill", "decode"):
                if ph_n in b_e.phases:
                    for sa in b_e.static_actions:
                        if isinstance(sa.region.channels, (list, tuple)):
                            ph_map[ph_n].update(int(ch) for ch in sa.region.channels)
    dropped_raw_by_ffn: dict[str, set[int]] = {}
    for f_site_k, ph_sets in dropped_by_ffn_phase.items():
        if ph_sets["prefill"] != ph_sets["decode"]:
            raise ConfigValidationError(
                f"export_compressed_tensors requires identical static FFN channel skips across 'prefill' and 'decode' at {f_site_k!r}; "
                "phase-specific skips cannot be baked into static vLLM/SGLang weights (use omnispeed.save_compressed())."
            )
        dropped_raw_by_ffn[f_site_k] = ph_sets["prefill"]
    # Note: MWOP channel permutations are 100% preserved transparently because `gate_proj`, `up_proj` rows
    # and `down_proj` columns are already permuted in-place ($P^\top P = I$ requires zero custom kernel in vLLM!).

    quant_by_mod_path: dict[str, CanonicalInt4Weight] = {}
    ignore_targets: list[str] = []
    for raw_key, val in p_state.artifacts.items():
        if not (isinstance(raw_key, tuple) and len(raw_key) == 2 and raw_key[0] == "_canon_w4"):
            continue
        p_key = str(raw_key[1])
        if p_key not in p_state.projections:
            continue
        canon, _, inv_sc, _ = val
        if inv_sc is not None:
            raise ConfigValidationError(
                f"export_compressed_tensors requires pure weight-only W4G128 without extra input_scale_inv at {p_key!r}."
            )
        mp_obj = p_state.projections[p_key]
        raw_m = orig_mp_mods.get(p_key, mp_obj.raw_module)
        m_path = _find_module_attr_path(unwrapped, mp_obj.module) or _find_module_attr_path(unwrapped, raw_m)
        if m_path:
            quant_by_mod_path[m_path] = canon

    fused_prefixes = tuple(
        f"{m_n}." for m_n, m_v in unwrapped.named_modules(remove_duplicate=False) if m_n and isinstance(m_v, FusedProjection)
    )
    export_sd: dict[str, torch.Tensor] = {}
    for m_name, mod in unwrapped.named_modules():
        if m_name in quant_by_mod_path:
            c = quant_by_mod_path[m_name]
            export_sd[f"{m_name}.weight_packed"] = c.qweight.detach().cpu().contiguous()  # check_public: allow-cold-sync
            export_sd[f"{m_name}.weight_scale"] = c.scales.detach().cpu().contiguous()  # check_public: allow-cold-sync
            export_sd[f"{m_name}.weight_shape"] = torch.tensor(
                [c.out_features, c.in_features], dtype=torch.int64
            )
            if isinstance(c.bias, torch.Tensor):
                export_sd[f"{m_name}.bias"] = c.bias.detach().cpu().contiguous()  # check_public: allow-cold-sync
        elif isinstance(mod, nn.Linear) and "._fused" not in m_name and not any(
            m_name.startswith(fp[:-1]) for fp in fused_prefixes if fp
        ):
            ignore_targets.append(m_name)

    offloaded_by_mod = {id(m_mod): (sw, sb) for m_mod, sw, sb in runtime._stage40_offloaded}
    for p_key, orig_m in orig_mp_mods.items():
        mp_obj = p_state.projections.get(p_key)
        m_path = (_find_module_attr_path(unwrapped, mp_obj.module) if mp_obj is not None else None) or _find_module_attr_path(unwrapped, orig_m)
        if not m_path or m_path in quant_by_mod_path:
            continue
        ignore_targets.append(m_path)
        if id(orig_m) in offloaded_by_mod:
            sw, sb = offloaded_by_mod[id(orig_m)]
            export_sd[f"{m_path}.weight"] = sw.detach().cpu().contiguous()  # check_public: allow-cold-sync
            if sb is not None:
                export_sd[f"{m_path}.bias"] = sb.detach().cpu().contiguous()  # check_public: allow-cold-sync
        elif isinstance(getattr(orig_m, "weight", None), torch.Tensor) and orig_m.weight.numel() > 0:
            export_sd[f"{m_path}.weight"] = orig_m.weight.detach().cpu().contiguous()  # check_public: allow-cold-sync
            if isinstance(getattr(orig_m, "bias", None), torch.Tensor) and orig_m.bias.numel() > 0:
                export_sd[f"{m_path}.bias"] = orig_m.bias.detach().cpu().contiguous()  # check_public: allow-cold-sync

    skip_w = {f"{mp}.weight" for mp in quant_by_mod_path} | {f"{mp}.bias" for mp in quant_by_mod_path}
    for k_sd, v_sd in unwrapped.state_dict().items():
        if (
            k_sd in skip_w
            or "._fused." in k_sd
            or (fused_prefixes and any(k_sd.startswith(fp) for fp in fused_prefixes if fp))
            or v_sd.numel() == 0
        ):
            continue
        export_sd[k_sd] = v_sd.detach().cpu().contiguous()  # check_public: allow-cold-sync

    for f_site, raw_drop_set in dropped_raw_by_ffn.items():
        if not raw_drop_set:
            continue
        inv_map = p_state.artifacts.get(("_ffn_perm_inv", f_site))
        eff_drop = sorted({int(inv_map[c]) if isinstance(inv_map, (list, tuple)) and c < len(inv_map) else int(c) for c in raw_drop_set if c >= 0})
        r_idx = torch.tensor(eff_drop, dtype=torch.int64)
        for sfx in ("gate_proj", "up_proj", "down_proj"):
            p_k = f"{f_site}.{sfx}"
            mp_o = p_state.projections.get(p_k)
            raw_o = orig_mp_mods.get(p_k, mp_o.raw_module if mp_o is not None else None)
            m_p = (_find_module_attr_path(unwrapped, mp_o.module) if mp_o is not None else None) or (
                _find_module_attr_path(unwrapped, raw_o) if raw_o is not None else None
            )
            if not m_p:
                continue
            if sfx in ("gate_proj", "up_proj"):
                if f"{m_p}.weight_packed" in export_sd:
                    wp = export_sd[f"{m_p}.weight_packed"].clone()
                    ws = export_sd[f"{m_p}.weight_scale"].clone()
                    valid_r = r_idx[r_idx < wp.shape[0]]
                    wp.index_fill_(0, valid_r, -0x77777778)
                    ws.index_fill_(0, valid_r, 0.0)
                    export_sd[f"{m_p}.weight_packed"] = wp
                    export_sd[f"{m_p}.weight_scale"] = ws
                elif f"{m_p}.weight" in export_sd:
                    wf = export_sd[f"{m_p}.weight"].clone()
                    wf.index_fill_(0, r_idx[r_idx < wf.shape[0]], 0.0)
                    export_sd[f"{m_p}.weight"] = wf
                if f"{m_p}.bias" in export_sd:
                    bf = export_sd[f"{m_p}.bias"].clone()
                    bf.index_fill_(0, r_idx[r_idx < bf.shape[0]], 0.0)
                    export_sd[f"{m_p}.bias"] = bf
            elif f"{m_p}.weight" in export_sd:
                wd = export_sd[f"{m_p}.weight"].clone()
                wd.index_fill_(1, r_idx[r_idx < wd.shape[1]], 0.0)
                export_sd[f"{m_p}.weight"] = wd

    _save_tensor_dict(export_sd, out_dir / "model.safetensors", out_dir / "model.pt")

    cfg_dict: dict[str, Any] = {}
    cfg_obj = getattr(unwrapped, "config", None)
    if cfg_obj is not None and hasattr(cfg_obj, "to_dict"):
        cfg_dict = dict(cfg_obj.to_dict())
    elif cfg_obj is not None and hasattr(cfg_obj, "__dict__"):
        cfg_dict = {k: v for k, v in vars(cfg_obj).items() if not k.startswith("_")}
    g_sizes = {int(c.group_size) for c in quant_by_mod_path.values()}
    if len(g_sizes) > 1:
        raise ConfigValidationError(f"export_compressed_tensors requires uniform group_size, got {sorted(g_sizes)}.")
    eff_gs = next(iter(g_sizes), 128)
    cfg_dict["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "global_compression_ratio": None,
        "ignore": sorted(set(ignore_targets)),
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "input_activations": None,
                "output_activations": None,
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": eff_gs,
                },
            }
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2, sort_keys=True), encoding="utf-8")
    return out_dir


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "OMNISPEED_META_FILENAME",
    "export_compressed_tensors",
    "load_compressed",
    "save_compressed",
]
