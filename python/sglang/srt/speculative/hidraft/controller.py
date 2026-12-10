"""HiDraft controller binding target page scoring to DFlash2 draft attention.

The draft attends non-causally over its block plus the selected far pages and
the recent run, read from the resident draft KV pool.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.kernels.ops.speculative.hidraft.attn import (
    hidraft_attend,
    rope_tables_from_module,
)
from sglang.kernels.ops.speculative.hidraft.scan import PAGE_SIZE as HIDRAFT_PAGE_SIZE
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.hidraft.config import (
    HIDRAFT_DEFAULT_BUDGET,
    HiDraftConfig,
    get_hidraft_config,
)
from sglang.srt.speculative.hidraft.scorer import TargetPageScorer

logger = logging.getLogger(__name__)


def _discover_draft_attn_pairs(
    draft_model: torch.nn.Module,
) -> list[tuple[torch.nn.Module, RadixAttention]]:
    """Find ``(parent_attn_module, RadixAttention)`` pairs in layer order."""
    pairs: list[tuple[torch.nn.Module, RadixAttention]] = []
    seen: set[int] = set()
    for mod in draft_model.modules():
        attn = getattr(mod, "attn", None)
        if isinstance(attn, RadixAttention) and id(attn) not in seen:
            seen.add(id(attn))
            pairs.append((mod, attn))
    return pairs


def _bind_target_hooks(
    target_model_runner, scorer: TargetPageScorer, controller: HiDraftController
) -> None:
    """Attach model-agnostic hooks to target ModelRunner, pick_attn, and LogitsProcessor.

    The verify-pick side stream is joined from ``LogitsProcessor.forward`` because
    the join must be recorded inside the captured target-verify CUDA graph.
    """
    target_model_runner.hidraft_controller = controller
    scorer.pick_attn._hidraft_target_hook = controller
    for mod in target_model_runner.model.modules():
        if isinstance(mod, LogitsProcessor):
            mod._hidraft_hook = controller


class HiDraftController:
    """Orchestrates HiDraft: target page scoring and the draft attention that reads it."""

    def __init__(
        self,
        *,
        cfg: HiDraftConfig,
        target_model_runner,
        draft_model_runner,
        verify_width: int,
        budget: int,
        window: int,
        compact_rope: bool,
    ) -> None:
        self.cfg = cfg
        self.tmr = target_model_runner
        self.dmr = draft_model_runner
        self.device = target_model_runner.device
        self.budget = int(budget)
        self.window = int(window)
        self.recent = int(cfg.recent)
        self.compact_rope = bool(compact_rope)

        draft_pairs = _discover_draft_attn_pairs(draft_model_runner.model)
        if not draft_pairs:
            raise RuntimeError("HiDraft: draft model has no RadixAttention layers.")
        self.draft_pairs = draft_pairs
        self.layer_id_to_idx: dict[int, int] = {
            attn.layer_id: i for i, (_, attn) in enumerate(draft_pairs)
        }
        # Dequant scales of the cached (e.g. FP8) draft KV, per draft layer.
        self._kv_scales: list[tuple[float, float]] = [
            (
                float(attn.k_scale_float) if attn.k_scale_float is not None else 1.0,
                float(attn.v_scale_float) if attn.v_scale_float is not None else 1.0,
            )
            for _, attn in draft_pairs
        ]

        self.d_pool = draft_model_runner.token_to_kv_pool
        self.d_r2t = (
            draft_model_runner.req_to_token_pool.req_to_token
            if draft_model_runner.req_to_token_pool is not None
            else None
        )
        self.draft_k = [
            self.d_pool.get_key_buffer(attn.layer_id) for _, attn in draft_pairs
        ]
        self.draft_v = [
            self.d_pool.get_value_buffer(attn.layer_id) for _, attn in draft_pairs
        ]

        R, ctx = target_model_runner.req_to_token_pool.req_to_token.shape

        # RoPE compaction tables, needed only with compact_rope=True.
        self.cos: Optional[torch.Tensor] = None
        self.sin: Optional[torch.Tensor] = None
        if self.compact_rope:
            parent0, attn0 = draft_pairs[0]
            rot = getattr(parent0, "rotary_emb", None)
            if rot is None or not getattr(rot, "is_neox_style", True):
                raise RuntimeError(
                    "HiDraft compact_rope=True requires NeoX RotaryEmbedding on the draft."
                )
            if int(getattr(rot, "rotary_dim", attn0.head_dim)) != int(attn0.head_dim):
                raise RuntimeError(
                    "HiDraft compact_rope=True requires full-head-dim NeoX RoPE on the draft."
                )
            self.cos, self.sin = rope_tables_from_module(
                rot, int(ctx) + 2 * HIDRAFT_PAGE_SIZE, self.device
            )

        self.scorer = TargetPageScorer(
            cfg=cfg,
            target_model_runner=target_model_runner,
            verify_width=verify_width,
            budget=self.budget,
        )
        self.sel = self.scorer.sel

        # Bind target & draft hooks.
        _bind_target_hooks(target_model_runner, self.scorer, self)
        for _, attn in draft_pairs:
            attn._hidraft_draft_hook = self

        logger.info(
            "HiDraftController attached: layers=%d, budget=%d, window=%d, "
            "recent=%d, compact_rope=%s",
            len(draft_pairs),
            self.budget,
            self.window,
            self.recent,
            self.compact_rope,
        )

    # ---- Factory constructors --------------------------------------------------------------------

    @classmethod
    def maybe_attach_dflash(cls, worker) -> Optional[HiDraftController]:
        spec = get_spec()
        if not spec.enable_hidraft:
            return None
        if (
            not getattr(worker, "_hosts_draft", True)
            or worker.draft_model_runner is None
        ):
            return None
        cfg = get_hidraft_config(spec.hidraft_config)
        from sglang.srt.speculative.dflash_utils import (
            get_dflash_attention_sliding_window_size,
        )

        draft_cfg = worker.draft_model_runner.model_config.hf_config
        native_window = get_dflash_attention_sliding_window_size(draft_cfg) or 0
        has_native_window = native_window > 0
        if not has_native_window:
            native_window = HIDRAFT_DEFAULT_BUDGET
        budget = cfg.budget or native_window
        if cfg.compact_rope == "auto":
            # Short-window / short-trained drafters need far pages re-rotated
            # next to the recent run; long-context-trained ones keep absolute RoPE.
            max_pos = int(getattr(draft_cfg, "max_position_embeddings", 0) or 0)
            compact_rope = has_native_window or max_pos <= 4096
        else:
            compact_rope = bool(cfg.compact_rope)
        return cls(
            cfg=cfg,
            target_model_runner=worker.target_worker.model_runner,
            draft_model_runner=worker.draft_model_runner,
            verify_width=int(worker.block_size),
            budget=budget,
            window=max(native_window, budget),
            compact_rope=compact_rope,
        )

    # ---- Target hooks (called by ModelRunner, RadixAttention, LogitsProcessor) -------------------

    def on_target_forward_start(self, fb) -> None:
        self.scorer.on_target_forward_start(fb)

    def on_target_attention(self, attn: RadixAttention, q: torch.Tensor, fb) -> None:
        self.scorer.on_target_attention(attn, q, fb)

    def on_target_forward_end(self, logits_metadata) -> None:
        self.scorer.on_target_forward_end(logits_metadata)

    # ---- Draft attention hooks (called by RadixAttention.forward) --------------------------------

    def on_draft_attention(
        self,
        attn: RadixAttention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fb,
        save_kv_cache: bool,
        kwargs: dict,
    ) -> Optional[torch.Tensor]:
        """Replace one draft attention call; ``None`` falls through to native."""
        if fb.batch_size == 0 or q.shape[0] == 0:
            return None
        li = self.layer_id_to_idx[attn.layer_id]
        k_scale, v_scale = self._kv_scales[li]
        return hidraft_attend(
            q,
            k,
            v,
            self.draft_k[li],
            self.draft_v[li],
            fb.req_pool_indices,
            fb.seq_lens,
            self.sel,
            self.cos,
            self.sin,
            scale=float(attn.scaling),
            window=self.window,
            recent=self.recent,
            compact_rope=self.compact_rope,
            k_scale=k_scale,
            v_scale=v_scale,
            req_to_token=self.d_r2t,
        )
