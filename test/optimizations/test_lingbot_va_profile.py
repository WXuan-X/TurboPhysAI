# SPDX-License-Identifier: BSD-3-Clause
"""Test compiler delegation and the 2.13 profile without a LingBot checkout."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml

from turbo_physai.optimizations.common.distributed.fsdp import configure_reduce_scatter
from turbo_physai.optimizations.models.lingbot_va import attention, fsdp, rotary


ROOT = Path(attention.__file__).parent


@pytest.mark.parametrize("options, expected", [
    ({"native_flex": True}, {}),
    ({"native_flex": True, "BLOCK_M": 64}, {"BLOCK_M": 64}),
    ({}, attention._DEFAULT),
])
def test_inductor_options(monkeypatch, options, expected):
    mask = object()
    model = SimpleNamespace(FlexAttnFunc=SimpleNamespace(attention_mask=mask))
    monkeypatch.setitem(sys.modules, "modules", SimpleNamespace(model=model))
    monkeypatch.setitem(sys.modules, "modules.model", model)
    call = Mock(side_effect=lambda q, k, v, **kw: q)
    monkeypatch.setattr(attention, "flex_call", call)
    forward = attention.attention_wrapper(lambda: None, options)
    x = torch.randn(1, 16, 2, 8, dtype=torch.bfloat16)
    torch.testing.assert_close(forward(SimpleNamespace(is_cross=False), x, x, x), x)
    assert call.call_args.kwargs == {"block_mask": mask, "kernel_options": expected}


def test_no_legacy_template_on_213():
    from turbo_physai.engine.config.generation_record import verify_generated

    path = ROOT / "configs/optimization_213.yaml"
    verify_generated(path)
    cfg = yaml.safe_load(path.read_text())
    groups = {g["id"]: g for g in cfg["optimization_groups"]}
    assert "lingbot_va.flex_template_backend" not in groups
    assert groups["lingbot_va.attention_backend"]["options"]["native_flex"]
    assert groups["lingbot_va.train_sync"]["options"]["disable_auto_gc"]
    assert cfg["compatibility"]["dependencies"]["torch"] == "==2.13.0"


def test_solution_asset_hash():
    table = ROOT / "blas/gfx936-54b2dd1c.csv"
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    assert digest in (ROOT / "blas/enable.sh").read_text()


def test_config_validation(monkeypatch):
    monkeypatch.delenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", raising=False)
    with pytest.raises(ValueError, match="native_flex"):
        attention.attention_wrapper(None, {"native_flex": 1})
    with pytest.raises(ValueError, match="adaptive_checkpoint"):
        fsdp.checkpoint_factory(None, {"adaptive_checkpoint": True})
    with pytest.raises(ValueError, match="paired_rope"):
        rotary.rotary_wrapper(None, {"paired_rope": "yes"})


def test_buffer_api_is_optional():
    assert not configure_reduce_scatter(object(), 2)
    with pytest.raises(ValueError):
        configure_reduce_scatter(object(), True)
    model = Mock()
    assert configure_reduce_scatter(model, 2)
    model.set_reduce_scatter_max_input_buffers.assert_called_once_with(2, recurse=True)
