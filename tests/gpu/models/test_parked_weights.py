#!/usr/bin/env python
"""Frozen weights parked in pinned host memory: the device bytes they free, which tensors stay, reads alike through a
forward and its gradients, a clone, a concatenation, a copy to the host and the state dict, and a restore's bytes and
its restart of the stash's measurement and the layer graphs' count. Muse Glimmer's frozen vision weights and input
embedding parked by a text row's training forward, its losses and gradients unchanged, the vision weights brought back
by an image row for good while the embedding stays, the embedding reading each distinct token's row once with no
host read, and NaN for a token off its table, and both kept
on the device across ranks, with the knob off, outside a training forward and while trained. The embedding's normed
rows read in place of its norm, bit for bit."""

import copy
import os
from unittest import mock

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer as glimmer

from halo.kernels import row_gather
from halo.models import layer_graphs, parked_weights, recompute_stash
from halo.models.families import muse_glimmer as family
from halo.models.parked_weights import is_parked, park_weights, restore_weights
from tests.common.composite_rows import composite_model_and_rows
from tests.common.harness import gpu_test_main, record_check

WIDTH = 1024


def _module() -> nn.ModuleDict:
    """A frozen whole weight, a trained layer behind it, a frozen weight two layers share and a frozen transposed one."""
    torch.manual_seed(0)
    root = nn.ModuleDict(
        {
            "frozen": nn.Linear(WIDTH, 2 * WIDTH, bias=False),
            "trained": nn.Linear(2 * WIDTH, 64),
            "tied_a": nn.Linear(64, 64, bias=False),
            "tied_b": nn.Linear(64, 64, bias=False),
        }
    ).to("cuda", torch.bfloat16)
    root.tied_b.weight = root.tied_a.weight
    root.register_parameter("transposed", nn.Parameter(torch.randn(64, 32, device="cuda", dtype=torch.bfloat16).t()))
    for parameter in (root.frozen.weight, root.tied_a.weight, root.transposed):
        parameter.requires_grad_(False)
    return root


def _step(root: nn.ModuleDict, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    root.zero_grad(set_to_none=True)
    out = root.trained(root.frozen(x))
    out.float().square().sum().backward()
    return out.detach(), root.trained.weight.grad.clone()


def test_parked_weights_read_alike_and_free_the_device() -> None:
    root = _module()
    x = torch.randn(8, WIDTH, device="cuda", dtype=torch.bfloat16)
    want_out, want_grad = _step(root, x)
    want = root.frozen.weight.detach().clone()
    root.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    freed = park_weights(root, list(root.parameters()))
    weight = root.frozen.weight
    assert freed == weight.nbytes == 2 * WIDTH * WIDTH * torch.bfloat16.itemsize, freed
    assert torch.cuda.memory_allocated() == before - freed, (before, torch.cuda.memory_allocated(), freed)
    assert [name for name, p in root.named_parameters() if is_parked(p)] == ["frozen.weight"]
    assert type(weight) is nn.Parameter and weight.is_cuda and not weight.requires_grad
    assert weight.shape == want.shape and weight.dtype == want.dtype and weight.is_contiguous()
    out, grad = _step(root, x)
    assert torch.equal(out, want_out) and torch.equal(grad, want_grad)
    reads = {
        "clone": weight.clone(),
        "cat": torch.cat([weight, weight])[: weight.shape[0]],
        "host": weight.cpu().cuda(),
        "state_dict": root.state_dict()["frozen.weight"],
        "cast": weight.float().to(weight.dtype),
    }
    differ = [name for name, read in reads.items() if not torch.equal(read, want)]
    assert not differ, f"parked reads differ: {differ}"
    assert park_weights(root, [weight]) == 0, "a parked weight parked again"
    root.zero_grad(set_to_none=True)
    del out, grad, reads
    assert restore_weights([weight, root.trained.weight], "a test asked") == freed
    assert not is_parked(weight) and torch.equal(weight, want)
    assert torch.cuda.memory_allocated() == before, (before, torch.cuda.memory_allocated())
    out, grad = _step(root, x)
    assert torch.equal(out, want_out) and torch.equal(grad, want_grad)


def test_a_restore_restarts_the_stash_and_graph_counts() -> None:
    """Steps measured with the weights away no longer hold: the stash measures again, and the layer graphs count their
    steady steps again or, once captured, close."""
    root = _module()
    with (
        mock.patch.object(recompute_stash, "_budget", recompute_stash._Budget()) as budget,
        mock.patch.object(layer_graphs, "_session", layer_graphs._Session()) as session,
    ):
        park_weights(root, [root.frozen.weight])
        budget.steps, budget.limit = recompute_stash.MEASURED_STEPS + 2, 1 << 30
        session.streak = layer_graphs.STABLE_STEPS - 1
        restore_weights([root.frozen.weight], "a test asked")
        assert (budget.steps, budget.limit, session.streak) == (0, None, 0)
        park_weights(root, [root.frozen.weight])
        session.captured.append(root.trained)
        with mock.patch.object(layer_graphs._Session, "close") as close:
            restore_weights([root.frozen.weight], "a test asked")
        close.assert_called_once()
        assert "a test asked" in close.call_args.args[0], close.call_args


def _glimmer() -> tuple[nn.Module, dict, dict]:
    """The tiny composite on the device with its vision modules, input embedding and head frozen, as a LoRA run leaves
    them, and its image and text rows."""
    torch.manual_seed(0)
    model, image_row, text_row = composite_model_and_rows("muse_glimmer")
    model = model.to("cuda", torch.bfloat16)
    frozen = [*family._vision_parameters(model.model), *family._input_embedding_weights(model.model)]
    for parameter in [*frozen, model.lm_head.weight]:
        parameter.requires_grad_(False)
    image_row = {key: value.cuda() for key, value in image_row.items()}
    image_row["pixel_values"] = image_row["pixel_values"].to(torch.bfloat16)
    return model, image_row, {key: value.cuda() for key, value in text_row.items()}


def _losses(model: nn.Module, row: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    loss = model(**row, use_cache=False).loss
    loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _assert_same(got: tuple, want: tuple, row: str) -> None:
    assert torch.equal(got[0], want[0]), (row, got[0].item(), want[0].item())
    assert got[1].keys() == want[1].keys(), row
    differ = [name for name, grad in got[1].items() if not torch.equal(grad, want[1][name])]
    assert not differ, f"{row}: gradients differ: {differ}"


def test_glimmer_parks_its_frozen_weights_through_text_rows() -> None:
    model, image_row, text_row = _glimmer()
    twin = copy.deepcopy(model)
    with mock.patch.dict(os.environ, {"HALO_PARK_WEIGHTS": "0"}):
        want_text, want_image = _losses(twin, text_row), _losses(twin, image_row)
    vision = family._vision_parameters(model.model)
    (embedding,) = family._input_embedding_weights(model.model)
    assert vision and not any(is_parked(p) for p in model.parameters())
    assert not any(is_parked(p) for p in twin.parameters())
    got_text = _losses(model, text_row)
    assert model.model.__dict__[family._PARKED_ATTR] is True and all(is_parked(p) for p in vision)
    assert is_parked(embedding) and embedding is model.get_input_embeddings().weight
    _assert_same(got_text, want_text, "text row")
    got_image = _losses(model, image_row)
    assert model.model.__dict__[family._PARKED_ATTR] is False and not any(is_parked(p) for p in vision)
    _assert_same(got_image, want_image, "image row")
    # Once back, the vision weights stay, since images may come again; every row reads the embedding where it is.
    _assert_same(_losses(model, text_row), want_text, "text row after the image row")
    assert not any(is_parked(p) for p in vision) and is_parked(embedding)


def test_glimmer_parks_only_frozen_weights_in_a_single_rank_training_forward() -> None:
    model, _, text_row = _glimmer()
    vision = family._vision_parameters(model.model)
    (embedding,) = family._input_embedding_weights(model.model)
    with mock.patch.object(family, "is_multi_rank_run", return_value=True):
        _losses(model, text_row)
    with mock.patch.dict(os.environ, {"HALO_PARK_WEIGHTS": "0"}):
        _losses(model, text_row)
    with torch.no_grad():
        model(**text_row, use_cache=False)
    model.eval()
    with torch.no_grad():
        model(**text_row, use_cache=False)
    model.train()
    assert not any(is_parked(p) for p in model.parameters()) and family._PARKED_ATTR not in model.model.__dict__
    trained = vision[0]
    for parameter in (trained, embedding):
        parameter.requires_grad_(True)
    _losses(model, text_row)
    assert not is_parked(trained) and all(is_parked(p) for p in vision[1:]) and not is_parked(embedding)


def test_a_parked_embedding_reads_each_distinct_row_once() -> None:
    """Glimmer's input embedding, parked, reads each distinct token's row from the host once, with no host read, and
    returns what it returned on the device, bit for bit; a token off its table gives a row of NaN."""
    torch.manual_seed(0)
    embedding = glimmer.MuseGlimmerTextNormedEmbedding(1000, WIDTH, padding_idx=0).to("cuda", torch.bfloat16)
    embedding.requires_grad_(False)
    ids = torch.randint(40, (2, 300), device="cuda")
    want = embedding(ids)
    park_weights(embedding, [embedding.weight])
    named, launch = [], row_gather.launch

    def keeping(kernel, grid, *args, **kwargs):
        launch(kernel, grid, *args, **kwargs)
        if kernel is row_gather._name_kernel:
            named.append(args[1])

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with mock.patch.object(row_gather, "launch", keeping):
            got = embedding(ids)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert is_parked(embedding.weight) and torch.equal(got, want)
    flat = ids.reshape(-1)
    readers = int((named[0][flat] == torch.arange(flat.numel(), device="cuda")).sum())
    assert readers == ids.unique().numel() < ids.numel(), (readers, ids.unique().numel())
    off = embedding(torch.tensor([[5, 1000]], device="cuda"))
    assert off[0, 1].isnan().all() and not off[0, 0].isnan().any(), "a token off the table gave a row of numbers"


def test_a_parked_normed_embedding_reads_its_normed_rows() -> None:
    """Glimmer's input embedding, parked with its normed rows, runs no norm on a call of 16 tokens or more and returns
    what it returned on the device, bit for bit, the rows of the last, overlapping chunk too; a shorter call or one
    whose norm has a hook runs the norm. Rows that differ from the norm's own by a bit stay unused."""
    torch.manual_seed(0)
    embedding = glimmer.MuseGlimmerTextNormedEmbedding(5000, WIDTH, padding_idx=0).to("cuda", torch.bfloat16)
    embedding.requires_grad_(False)
    calls = {(1, 15): [15], (1, 16): [], (2, 300): [], (1, 4133): []}
    ids = {shape: torch.randint(5000, shape, device="cuda") for shape in calls}
    ids[(1, 16)][0, :8] = torch.arange(4992, 5000, device="cuda")
    want = {shape: embedding(tokens) for shape, tokens in ids.items()}
    twin = copy.deepcopy(embedding)
    park_weights(embedding, [embedding.weight])
    with mock.patch.dict(os.environ, {"HALO_MUSE_GLIMMER_KERNELS": "1"}):
        family._park_normed_rows(embedding)
    assert family._NORMED_ATTR in embedding.__dict__
    norm_forward, ran = glimmer.MuseGlimmerRMSNorm.forward, []

    def counting(self, hidden_states):
        ran.append(hidden_states.shape[:-1].numel())
        return norm_forward(self, hidden_states)

    with mock.patch.object(glimmer.MuseGlimmerRMSNorm, "forward", counting):
        for shape, tokens in ids.items():
            ran.clear()
            assert torch.equal(embedding(tokens), want[shape]), shape
            assert ran == calls[shape], (shape, ran)
        handle = embedding.embed_norm.register_forward_hook(lambda *args: None)
        ran.clear()
        assert torch.equal(embedding(ids[(2, 300)]), want[(2, 300)]) and ran == [600], ran
        handle.remove()
    park_weights(twin, [twin.weight])
    row_map = parked_weights.park_row_map

    def off_by_a_bit(weight, transform, chunk_rows):
        return row_map(weight, lambda rows: transform(rows) * 1.01, chunk_rows)

    with mock.patch.object(family, "park_row_map", off_by_a_bit):
        family._park_normed_rows(twin)
    assert family._NORMED_ATTR not in twin.__dict__, "rows that differ from the norm's were taken"


@gpu_test_main(exact_world_size=1, prefix="parked_weights", partial_state=False)
def run(ctx) -> dict:
    family.apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "read_alike_and_free_the_device", test_parked_weights_read_alike_and_free_the_device)
    record_check(checks, "restore_restarts_counts", test_a_restore_restarts_the_stash_and_graph_counts)
    record_check(checks, "glimmer_parks_frozen_through_text", test_glimmer_parks_its_frozen_weights_through_text_rows)
    record_check(checks, "parked_embedding_distinct_rows", test_a_parked_embedding_reads_each_distinct_row_once)
    record_check(checks, "parked_normed_embedding_rows", test_a_parked_normed_embedding_reads_its_normed_rows)
    record_check(
        checks,
        "glimmer_parks_only_frozen_single_rank_training",
        test_glimmer_parks_only_frozen_weights_in_a_single_rank_training_forward,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
