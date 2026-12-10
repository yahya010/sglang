"""Unit tests for the HiDraft runtime."""

from __future__ import annotations

import pytest
import torch

from sglang.srt.speculative.hidraft.config import (
    parse_hidraft_config,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_config_parsing_and_validation():
    cfg = parse_hidraft_config(None)
    assert cfg.budget == 0 and cfg.recent == 512

    cfg2 = parse_hidraft_config(
        '{"budget": 2047, "recent": 512, "compact_rope": false}'
    )
    assert cfg2.budget == 2047 and cfg2.compact_rope is False

    with pytest.raises(ValueError, match="Unknown keys"):
        parse_hidraft_config('{"bogus": 1}')
    with pytest.raises(ValueError, match="must be > recent"):
        parse_hidraft_config('{"budget": 512, "recent": 512}')
    with pytest.raises(ValueError, match="exceeds max"):
        parse_hidraft_config('{"budget": 4096, "recent": 512}')


def test_config_types_and_file_path(tmp_path):
    with pytest.raises(ValueError, match="Invalid --hidraft-config"):
        parse_hidraft_config('{"budget": "abc"}')
    path = tmp_path / "hidraft.json"
    path.write_text('{"budget": 1535, "recent": 256}')
    cfg = parse_hidraft_config(str(path))
    assert cfg.budget == 1535 and cfg.recent == 256


def _launch_cfg(**overrides):
    from types import SimpleNamespace

    base = dict(
        enable_hidraft=True,
        hidraft_config=None,
        speculative_algorithm="DFLASH",
        device="cuda",
        pp_size=1,
        disaggregation_mode="null",
        dcp_size=1,
        attn_cp_size=1,
        enable_hisparse=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.mark.parametrize(
    "algo, ok", [("DFLASH", True), ("DSPARK", False), ("EAGLE3", False)]
)
def test_only_dflash_is_accepted(monkeypatch, algo, ok):
    """HiDraft is wired into the DFLASH worker only; other drafters fail at launch."""
    import sglang.srt.arg_groups.speculative_hook as hook

    monkeypatch.setattr(
        hook, "resolving_view", lambda _: _launch_cfg(speculative_algorithm=algo)
    )
    monkeypatch.setattr(hook, "attn_dp_enabled_of", lambda _: False)
    if ok:
        hook._resolve_hidraft(None)
    else:
        with pytest.raises(
            ValueError, match="does not support --speculative-algorithm"
        ):
            hook._resolve_hidraft(None)


def test_hisparse_is_rejected(monkeypatch):
    """HiSparse keeps most target KV on host; HiDraft's scorer needs it on GPU."""
    import sglang.srt.arg_groups.speculative_hook as hook

    monkeypatch.setattr(
        hook, "resolving_view", lambda _: _launch_cfg(enable_hisparse=True)
    )
    monkeypatch.setattr(hook, "attn_dp_enabled_of", lambda _: False)
    with pytest.raises(ValueError, match="HiSparse"):
        hook._resolve_hidraft(None)
