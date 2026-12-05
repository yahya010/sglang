"""Dynamically page-pooled host store and GPU LRU staging cache for HiDraft.

Short-context requests (length <= spill_threshold) allocate zero host pages,
zero GPU staging slots, and perform zero PCIe writes. Long-context requests
allocate 64-token pages on demand from a fixed host-memory budget and share a
bounded pool of GPU staging groups. A request owns one contiguous logical page
range ``[lo, hi)``, so per-step allocation is O(new pages). Resources return to
the free-lists when the slot is reused (new req_generation) or reclaimed after
the request finishes (``reclaim``).
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import torch

from sglang.kernels.ops.speculative.hidraft.attn import PageSelection
from sglang.kernels.ops.speculative.hidraft.pages import (
    PAGE_SIZE,
    PooledPageCache,
    alloc_host_pool,
    pooled_host_copy_from_ring,
    pooled_host_write,
    spill_ring_to_host,
    uva_view,
)
from sglang.srt.speculative.hidraft.config import (
    HIDRAFT_MAX_PICKED_PAGES,
    HiDraftConfig,
)

logger = logging.getLogger(__name__)


class DraftPageTier:
    """Pooled pinned host DRAM page store + shared GPU LRU staging pool."""

    def __init__(
        self,
        *,
        cfg: HiDraftConfig,
        max_reqs: int,
        max_ctx: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        budget: int,
        ring_k: list[torch.Tensor],
        ring_v: list[torch.Tensor],
        rpr: int,
        sink: int,
        min_pos: torch.Tensor,
    ) -> None:
        self.cfg = cfg
        self.R = int(max_reqs)
        self.P_MAX = -(-int(max_ctx) // PAGE_SIZE)
        self.L = int(num_layers)
        self.KVH = int(num_kv_heads)
        self.D = int(head_dim)
        self.dtype = dtype
        self.device = device
        self.budget = int(budget)
        self.ring_k = ring_k
        self.ring_v = ring_v
        self.rpr = int(rpr)
        self.sink = int(sink)
        self.min_pos = min_pos
        # Lazy spill threshold: requests staying below this never touch PCIe or host RAM.
        self.spill_threshold = max(
            PAGE_SIZE, self.budget - int(cfg.spill_margin) * PAGE_SIZE
        )

        elem_bytes = torch.empty((), dtype=dtype).element_size()
        self.page_bytes = self.L * 2 * PAGE_SIZE * self.KVH * self.D * elem_bytes

        # Size host page pool from host_memory_gb, capped at R * P_MAX.
        max_host_bytes = int(cfg.host_memory_gb * (1 << 30))
        self.host_cap = min(
            self.R * self.P_MAX, max(64, max_host_bytes // self.page_bytes)
        )

        # Size GPU staging groups from stage_memory_mb (default: up to min(R, 16) groups).
        slots_per_group = int(cfg.stage_slots)
        group_bytes = slots_per_group * self.page_bytes
        if cfg.stage_memory_mb > 0:
            max_groups = max(1, (cfg.stage_memory_mb * (1 << 20)) // group_bytes)
        else:
            max_groups = min(self.R, 16)
        self.num_groups = min(self.R, max(1, max_groups))
        self.slots_per_group = slots_per_group

        t0 = time.time()
        self.host = alloc_host_pool(
            self.host_cap, self.L, self.KVH, self.D, dtype=dtype
        )
        self.host_dev = uva_view(self.host, device)
        self.cache = PooledPageCache.alloc(
            self.num_groups,
            self.L,
            self.KVH,
            self.D,
            slots_per_group=slots_per_group,
            npick=HIDRAFT_MAX_PICKED_PAGES,
            dtype=dtype,
            device=device,
        )

        # Device lookup tables (CUDA-graph safe).
        self.host_page_table = torch.full(
            (self.R, self.P_MAX), -1, dtype=torch.int32, device=device
        )
        self.req_stage_group = torch.full(
            (self.R,), -1, dtype=torch.int32, device=device
        )

        # CPU O(1) free-lists for host pages and GPU stage groups.
        self._free_host: list[int] = list(range(self.host_cap - 1, -1, -1))
        self._free_groups: list[int] = list(range(self.num_groups - 1, -1, -1))
        # Logical pages [lo, hi) of slot r map to physical host pages _req_phys[r].
        self._req_lo: list[int] = [0] * self.R
        self._req_hi: list[int] = [0] * self.R
        self._req_phys: list[list[int]] = [[] for _ in range(self.R)]
        self._req_group: list[int] = [-1] * self.R
        self._warned_saturation = False
        self._req_min_pos_cpu: list[int] = [0] * self.R
        row_elems = self.KVH * self.D
        rk_flat = [rk.reshape(-1, row_elems) for rk in self.ring_k]
        rv_flat = [rv.reshape(-1, row_elems) for rv in self.ring_v]
        self._ring_k_ptrs = torch.tensor(
            [t.data_ptr() for t in rk_flat], dtype=torch.int64, device=device
        )
        self._ring_v_ptrs = torch.tensor(
            [t.data_ptr() for t in rv_flat], dtype=torch.int64, device=device
        )
        self._ring_k_stride = int(rk_flat[0].stride(0))
        self._ring_v_stride = int(rv_flat[0].stride(0))

        logger.info(
            "HiDraft DraftPageTier: host pool %d pages (%.2f GiB pinned, %.2fs), "
            "GPU stage %d groups x %d slots (%.1f MiB), lazy spill threshold %d tokens.",
            self.host_cap,
            self.host_cap * self.page_bytes / (1 << 30),
            time.time() - t0,
            self.num_groups,
            self.slots_per_group,
            self.num_groups * group_bytes / (1 << 20),
            self.spill_threshold,
        )

    @property
    def active_long_requests(self) -> int:
        return self.num_groups - len(self._free_groups)

    def _owns(self, r: int) -> bool:
        return self._req_hi[r] > self._req_lo[r] or self._req_group[r] >= 0

    def release_slot(self, r: int) -> None:
        """Return all host pages and GPU stage group owned by slot ``r``."""
        if self._req_phys[r]:
            self._free_host.extend(self._req_phys[r])
            self._req_phys[r] = []
            self.host_page_table[r, self._req_lo[r] : self._req_hi[r]].fill_(-1)
        self._req_lo[r] = self._req_hi[r] = 0
        g = self._req_group[r]
        if g >= 0:
            self._req_group[r] = -1
            self.req_stage_group[r] = -1
            self.cache.reset_group(g)
            self._free_groups.append(g)
        self._req_min_pos_cpu[r] = 0

    def reclaim(self, free_slots) -> None:
        """Release resources still held by finished requests (slots in ``free_slots``)."""
        owners = [r for r in range(self.R) if self._owns(r)]
        if not owners:
            return
        free = set(free_slots)
        for r in owners:
            if r in free:
                self.release_slot(r)

    def set_min_pos(self, r: int, min_pos: int) -> None:
        self._req_min_pos_cpu[r] = int(min_pos)

    def ensure_pages_for_prefill(
        self,
        slots: list[int],
        prefix_lens: list[int],
        extend_lens: list[int],
    ) -> None:
        """Allocate host pages + stage group only for requests crossing spill_threshold."""
        for r, pref, ext in zip(slots, prefix_lens, extend_lens):
            min_pos = self._req_min_pos_cpu[r]
            end_len = int(pref) + int(ext)
            if (end_len - min_pos) <= self.spill_threshold and not self._req_phys[r]:
                continue
            self._ensure_stage_group(r)
            end_page = min(self.P_MAX, -(-end_len // PAGE_SIZE))
            self._alloc_pages(r, min_pos // PAGE_SIZE, end_page)

    def ensure_pages_for_decode(
        self,
        slots: list[int],
        upper_seq_lens: list[int],
    ) -> None:
        """Ensure host pages exist for long decode requests; lazily spill short->long transitions."""
        for r, ulen in zip(slots, upper_seq_lens):
            ulen = int(ulen)
            min_pos = self._req_min_pos_cpu[r]
            was_short = not self._req_phys[r]
            if was_short and (ulen - min_pos) <= self.spill_threshold:
                continue
            end_page = min(self.P_MAX, -(-ulen // PAGE_SIZE) + 1)
            if (
                not was_short
                and end_page <= self._req_hi[r]
                and self._req_group[r] >= 0
            ):
                continue  # Steady state: nothing to allocate.
            self._ensure_stage_group(r)
            lo, hi = self._alloc_pages(r, min_pos // PAGE_SIZE, end_page)
            if was_short and hi > lo:
                # Short->long transition: spill pages already materialized in the GPU ring.
                spill_hi = min(hi, ulen // PAGE_SIZE)
                if spill_hi > lo:
                    page_ids = torch.arange(
                        lo, spill_hi, dtype=torch.int32, device=self.device
                    )
                    spill_ring_to_host(
                        self.ring_k,
                        self.ring_v,
                        self.host_dev,
                        self.host_page_table,
                        r,
                        min_pos,
                        page_ids,
                        rpr=self.rpr,
                        sink=self.sink,
                    )

    def _ensure_stage_group(self, r: int) -> None:
        if self._req_group[r] >= 0:
            return
        if not self._free_groups:
            self._warn_saturated("GPU stage-group pool")
            return
        g = self._free_groups.pop()
        self._req_group[r] = g
        self.cache.reset_group(g)
        self.req_stage_group[r] = g

    def _alloc_pages(self, r: int, start_page: int, end_page: int) -> tuple[int, int]:
        """Grow slot ``r``'s page range to cover ``[start_page, end_page)``.

        Returns the newly mapped logical range (empty when nothing was added).
        On host-pool saturation nothing is mapped; the planner then falls back to
        the native window for this request (lossless, lower acceptance).
        """
        if not self._req_phys[r]:
            self._req_lo[r] = self._req_hi[r] = start_page
        lo = self._req_hi[r]
        n = end_page - lo
        if n <= 0:
            return lo, lo
        if n > len(self._free_host):
            self._warn_saturated("host page pool")
            return lo, lo
        phys = self._free_host[-n:]
        del self._free_host[-n:]
        self._req_phys[r].extend(phys)
        self._req_hi[r] = end_page
        self.host_page_table[r, lo:end_page].copy_(
            torch.tensor(phys, dtype=torch.int32), non_blocking=True
        )
        return lo, end_page

    def _warn_saturated(self, what: str) -> None:
        if not self._warned_saturation:
            self._warned_saturation = True
            logger.warning(
                "HiDraft: %s exhausted; affected long requests fall back to the "
                "native draft window. Raise host_memory_gb / stage_memory_mb.",
                what,
            )

    def write_ctx_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        slot: torch.Tensor,
    ) -> None:
        """Graph-safe scatter into pooled host pages (no-op for short requests)."""
        pooled_host_write(
            k, v, positions, slot, layer_idx, self.host_dev, self.host_page_table
        )

    def copy_from_ring(
        self,
        locs: torch.Tensor,
        positions: torch.Tensor,
        *,
        commit_lens: Optional[torch.Tensor] = None,
        row_width: int = 0,
    ) -> None:
        """Graph-safe single-launch copy from ring rows into pooled host pages (no-op when hp < 0)."""
        pooled_host_copy_from_ring(
            self._ring_k_ptrs,
            self._ring_v_ptrs,
            self._ring_k_stride,
            self._ring_v_stride,
            locs,
            positions,
            self.host_dev,
            self.host_page_table,
            rpr=self.rpr,
            sink=self.sink,
            commit_lens=commit_lens,
            row_width=row_width,
        )

    def fetch(
        self,
        rpi: torch.Tensor,
        sel: PageSelection,
        *,
        active: Optional[torch.Tensor] = None,
    ) -> None:
        """Graph-safe LRU plan + persistent PCIe gather into the GPU stage."""
        self.cache.plan_and_gather(
            self.host_dev,
            self.host_page_table,
            self.req_stage_group,
            rpi,
            sel.far_n,
            sel.far_tok,
            sel.far_page,
            sel.far_slot,
            active=active,
        )

    def stage_kv_views(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(stage_k, stage_v)`` views ``[G*S, 64, KVH, D]`` for ``layer_idx``."""
        return self.cache.stage[:, layer_idx, 0], self.cache.stage[:, layer_idx, 1]

    def stats(self) -> dict:
        cs = self.cache.stats.tolist()
        return {
            "host_pages_total": self.host_cap,
            "host_pages_used": self.host_cap - len(self._free_host),
            "stage_groups_total": self.num_groups,
            "stage_groups_used": self.active_long_requests,
            "pages_fetched": cs[0],
            "pages_hit": cs[1],
            "picks_planned": cs[2],
        }
