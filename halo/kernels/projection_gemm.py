"""The frozen base weight's GEMM of a projection, ``a @ b`` or ``a @ b + beta * out`` written over ``out``, on the
kernel that ran it fastest on the H100 SXM for its shape and row count: a pinned cuBLASLt algorithm, QuACK's SM90 GEMM
on a pinned tile, or cuBLAS's own pick. cuBLAS picks 128-column tiles for an output 6,656 wide, which fill 132 SMs in
waves 79% busy at 1,024 and 2,048 rows; 208 divides 6,656 and 19,968, so a 256 x 208 tile fills them 97%."""

from __future__ import annotations

import bisect
import dataclasses
import functools

import torch

from halo.env import env_flag
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.pinned_gemm import LtConfig, pinned_product, takes_pinned

# The streaming multiprocessors of the H100 SXM, whose GEMMs the table below was measured on.
_TABLE_SMS = 132
_QUACK_DTYPES = (torch.bfloat16, torch.float16)


@dataclasses.dataclass(frozen=True)
class QuackTile:
    """A tile of QuACK's SM90 GEMM: its rows and columns, the cluster of tiles that share their loads, and whether two
    warp groups alternate tiles (ping-pong) or split one (cooperative)."""

    tile_m: int
    tile_n: int
    cluster_m: int = 2
    cluster_n: int = 1
    pingpong: bool = False


# By the output's width n, the inner size k and whether b is the weight as stored (the input's gradient) or transposed
# (the forward): from each row count on, the kernel that ran fastest at 1,024, 2,048, 4,096 and 6,144 rows in a CUDA
# graph of 20 calls on the H100 SXM with cuBLAS 13.8 and QuACK 0.6.4, or None where cuBLAS's own pick was within 1% of
# the fastest. QuACK's tiles are 12 of the 32 timed, which lose under 0.05% of a layer's projection GEMM time at each
# row count against all 32. From 8,192 rows, where QuACK went untimed, cuBLAS runs every product. A second sweep timed
# each product of the default config sustained, the fastest few back to back in CUDA graphs of about 8 ms, 15 rounds in
# rotating order; where a kernel's upper quartile sat more than 1% under the pick's lower quartile, it took the entry.
# At 4,096 rows, the eager 4,096 x 1 point's, the input gradients of down and of o's fold take QuACK tiles that timed
# level with cuBLAS's pick: eagerly, its pick queues a 4-byte memset before each call and starts only once the kernel
# before it ends, where QuACK's kernels launch as programmatic dependents. While held weights copied in, the memset and
# the two starts took 40 to 58 us a call (nsys, v129 at 4,096 x 1).
_TABLE: dict[tuple[int, int, bool], tuple[tuple[int, LtConfig | QuackTile | None], ...]] = {
    # The forward of k and v.
    (256, 6656, False): (
        (2048, LtConfig(algo=66, tile=318, stages=35, custom=3, cluster=7)),
        (4096, LtConfig(algo=66, tile=400, stages=35, custom=3, cluster=9)),
        (6144, LtConfig(algo=66, tile=33, stages=35, custom=3, cluster=5)),
        (8192, None),
    ),
    # The forward of q and the attention's gate.
    (4096, 6656, False): (
        (1024, QuackTile(128, 256)),
        (2048, LtConfig(algo=66, tile=23, stages=35, custom=4, cluster=3)),
        (4096, QuackTile(128, 208, pingpong=True)),
        (6144, QuackTile(256, 192)),
        (8192, None),
    ),
    # The forward of o.
    (6656, 4096, False): (
        (1024, QuackTile(256, 208)),
        (2048, QuackTile(128, 208, pingpong=True)),
        (6144, QuackTile(128, 192, pingpong=True)),
        (8192, None),
    ),
    # The forward of down.
    (6656, 19968, False): (
        (1024, QuackTile(256, 208)),
        (4096, QuackTile(256, 208, cluster_m=1, cluster_n=2)),
        (8192, None),
    ),
    # The forward of gate and up.
    (19968, 6656, False): (
        (2048, QuackTile(256, 208)),
        (4096, QuackTile(256, 192)),
        (8192, None),
    ),
    # The input gradient of k and v.
    (6656, 256, True): (
        (1024, QuackTile(128, 224)),
        (4096, QuackTile(128, 192, pingpong=True)),
        (6144, QuackTile(128, 224)),
        (8192, None),
    ),
    # The input gradient of q and the attention's gate.
    (6656, 4096, True): (
        (1024, QuackTile(256, 208)),
        (4096, QuackTile(128, 192, pingpong=True)),
        (8192, None),
    ),
    # The input gradient of gate and up.
    (6656, 19968, True): (
        (1024, QuackTile(256, 208)),
        (4096, QuackTile(256, 208, cluster_m=1, cluster_n=2)),
        (6144, QuackTile(256, 160, cluster_m=1, cluster_n=2)),
        (8192, None),
    ),
    # The input gradient of down.
    (19968, 6656, True): (
        (1024, QuackTile(256, 208)),
        (2048, QuackTile(128, 192, pingpong=True)),
        # 1.5% and 1.0% faster than cuBLAS's pick in the first sweep and in a sustained one at the power cap.
        (4096, QuackTile(256, 192, cluster_m=1, cluster_n=2)),
        (8192, None),
    ),
    # The forward of gate and up with their LoRA B products folded in along the inner dimension, 6,720 wide (see
    # lora_linear's fold), and their input gradients into the padded gradient: the fastest of 5 and 7 kernels, timed
    # as above at 1,024, 2,048 and 6,144 rows. At 4,096 rows cuBLAS's pick ran the two input gradients, beta 0 then 1,
    # in 3,090 us to the 2,048-row tile's 3,406 us and 3,389 us or more on each of 7 other tiles (CUDA graphs of 10
    # pairs, median of 7 replays), and the forward in 1,459 us to 1,487 us or more on 10 tiles.
    (19968, 6720, False): (
        (1024, QuackTile(256, 208)),
        (2048, QuackTile(128, 192, pingpong=True)),
        (4096, None),
        (6144, QuackTile(256, 192)),
        (8192, None),
    ),
    (6720, 19968, True): (
        (1024, QuackTile(256, 208)),
        (2048, QuackTile(128, 224)),
        (4096, None),
        (6144, QuackTile(128, 224)),
        (8192, None),
    ),
    # The forward of o with its LoRA B product folded in, 4,160 wide, and its input gradient into the padded gradient:
    # the fastest of 10 kernels each, timed as above at 1,024, 2,048, 4,096 and 6,144 rows.
    (6656, 4160, False): (
        (1024, QuackTile(256, 208)),
        (4096, QuackTile(128, 208, pingpong=True)),
        (6144, QuackTile(128, 192, pingpong=True)),
        (8192, None),
    ),
    (4160, 6656, True): (
        # 0.4% faster than cuBLAS's pick sustained at the power cap, on 1.1% less energy.
        (4096, QuackTile(256, 128)),
        (6144, QuackTile(256, 192)),
        (8192, None),
    ),
    # The forward of down with its LoRA B product folded in, 20,032 wide, and its input gradient into the padded
    # gradient, at the row counts the fold runs at: the fastest of 10 kernels each, timed as above at 1,024 and 2,048
    # rows.
    (6656, 20032, False): (
        (1024, QuackTile(256, 208, cluster_m=1, cluster_n=2)),
        (2048, QuackTile(256, 208)),
        (3072, None),
    ),
    (20032, 6656, True): (
        (1024, QuackTile(128, 256)),
        (3072, None),
    ),
    # The input gradients of q, k and v with their LoRA B products folded in, 6,720, 6,784 and 6,848 wide, into the
    # padded gradient. cuBLAS runs their forwards.
    (6720, 4096, True): (
        (1024, QuackTile(256, 208)),
        (2048, None),
        (4096, QuackTile(128, 192, pingpong=True)),
        (8192, None),
    ),
    (6784, 256, True): (
        (4096, QuackTile(128, 256)),
        (8192, None),
    ),
    (6848, 256, True): (
        (1024, QuackTile(128, 192, pingpong=True)),
        (8192, None),
    ),
    # The fused head's product of the hidden states' gradient (cross_entropy's chunks of 768 to 1,536 rows, by 256):
    # a chunk's logits' gradient times the head as stored, 202,048 deep. Timed alone in CUDA graphs of 6 calls, 5
    # rounds in rotating order: at 1,024 rows QuACK's 256 x 208 tile in clusters of 1 x 2 took 3.51 ms to cuBLAS's
    # 4.65 ms; at 768, 1,280 and 1,536 rows none of 7 QuACK tiles beat cuBLAS's pick.
    (6656, 202048, True): (
        (1024, QuackTile(256, 208, cluster_m=1, cluster_n=2)),
        (1280, None),
    ),
    # Its logits' product, the head transposed, 6,656 deep, timed the same way: QuACK's ping-pong tiles 128 rows tall
    # took 6.3% less time than cuBLAS's pick at 1,024 rows and 9.0% less at 1,280; at 768 and 1,536 rows the best
    # tile's rounds overlapped cuBLAS's.
    (202048, 6656, False): (
        (1024, QuackTile(128, 208, pingpong=True)),
        (1280, QuackTile(128, 192, pingpong=True)),
        (1536, None),
    ),
}

# By the output's width n and the inner size k, the tile of the product whose epilogue writes the SiLU GLU of the gate
# and the product beside it (glu_epilogue), from each row count on, or None to run the combine's kernel after the
# product: up with its LoRA B product folded in, at the row counts the pair fold runs at. Under CUDA graph replay on
# the H100, the product writing the GLU took 361.5, 723.6, 1,435.5 and 2,127.4 µs at 1,024, 2,048, 4,096 and 6,144
# rows, against 382.5, 771.2, 1,594.9 and 2,385.5 µs for the plain table's tile and the combine's kernel after it; each
# tile is the fastest of the 11 QuACK builds for it, median of 9 rounds.
_GLU_TABLE: dict[tuple[int, int], tuple[tuple[int, QuackTile | None], ...]] = {
    (19968, 6720): (
        (1024, QuackTile(128, 208, pingpong=True)),
        (3072, QuackTile(128, 192, pingpong=True)),
        (8192, None),
    ),
}


# From each row count on, whether lora_linear folds the LoRA B products of the projections on one input into their
# GEMMs, by the layout it folds them in. A gate and up pair: their folded forward and backward, timed as the table
# above, ran 6.4%, 4.3%, 0.1% and 5.4% faster at 1,024, 2,048, 4,096 and 6,144 rows than the unfolded ones; the norm
# before writes the input into the wider buffer, and up's folded GEMM writes the GLU (_GLU_TABLE). One trailing, the
# attention's o: its folded forward and backward ran 11.9%, 8.9%, 8.4% and 6.2% faster at 1,024, 2,048, 4,096 and 6,144
# rows. Three trailing, the attention's q, k and v beside its frozen gate: their folded forward and backward, the gate
# on the input's window, ran 9.5%, 7.1%, 2.6% and 4.3% faster at 1,024, 2,048, 4,096 and 6,144 rows, each GEMM on its
# fastest kernel. One trailing on an input 19,968 wide, the MLP's down: its folded GEMMs ran 13.3% and 4.8% faster at
# 1,024 and 2,048 rows, and 3.6% and 1.1% slower at 4,096 and 6,144. A layout and input width take their own entry over
# the layout's.
_FOLD_ROWS = {
    ("pair", 2): ((1, True), (8192, False)),
    ("trailing", 1): ((1, True), (8192, False)),
    ("trailing", 1, 19968): ((1, True), (3072, False)),
    ("trailing", 3): ((1, True), (8192, False)),
}


def uses_projection_gemm() -> bool:
    """``HALO_PROJECTION_GEMM`` (default on)."""
    return env_flag("HALO_PROJECTION_GEMM", True)


def _at_rows(entries: tuple, rows: int):
    """The value of the ``(first row count, value)`` entry that covers ``rows``, or ``None`` before the first."""
    index = bisect.bisect_right([first for first, _ in entries], rows) - 1
    return entries[index][1] if index >= 0 else None


def folds_lora_at(rows: int, device: torch.device, layout: tuple[str, int], width: int) -> bool:
    """Whether the GEMMs of LoRA projections on one input ``width`` wide run faster with their B products folded in, in
    the fold's ``layout`` (its kind and how many it folds), at ``rows`` rows on ``device``: on the GPU the table was
    measured on, with the table on, at the row counts ``_FOLD_ROWS`` names for that layout and width, or else for that
    layout."""
    entries = _FOLD_ROWS.get((*layout, width), _FOLD_ROWS.get(layout))
    if entries is None or device.type != "cuda" or not uses_projection_gemm():
        return False
    if not _on_table_gpu(device.index if device.index is not None else torch.cuda.current_device()):
        return False
    return bool(_at_rows(entries, rows))


@functools.cache
def _on_table_gpu(device_index: int) -> bool:
    properties = torch.cuda.get_device_properties(device_index)
    return (properties.major, properties.minor) == (9, 0) and properties.multi_processor_count == _TABLE_SMS


def _kernel(rows: int, n: int, k: int, stored: bool) -> LtConfig | QuackTile | None:
    return _at_rows(_TABLE.get((n, k, stored), ()), rows)


@functools.cache
def _quack_gemm(tile: QuackTile):
    """QuACK's GEMM past its autotuner, on ``tile``."""
    # quack reads QUACK_CACHE_DIR at import, which the run setup anchors before any kernel runs.
    from quack.gemm_config import GemmConfig  # noqa: PLC0415 — SM90 kernel stack, imported after the cache anchor
    from quack.gemm_interface import gemm_tuned  # noqa: PLC0415 — SM90 kernel stack, imported after the cache anchor

    config = GemmConfig(
        tile_m=tile.tile_m,
        tile_n=tile.tile_n,
        pingpong=tile.pingpong,
        cluster_m=tile.cluster_m,
        cluster_n=tile.cluster_n,
        swap_ab=False,
        device_capacity=9,
        is_dynamic_persistent=False,
        use_tma_gather=False,
    )
    return functools.partial(gemm_tuned.fn, config=config)


def _tma_aligned(t: torch.Tensor) -> bool:
    """A 2-D operand TMA loads: one unit stride, the other a multiple of 16 bytes, 16-byte aligned."""
    if t.dim() != 2 or 1 not in t.stride():
        return False
    other = t.stride(0) if t.stride(1) == 1 else t.stride(1)
    return (other * t.element_size()) % 16 == 0 and t.data_ptr() % 16 == 0


def _takes_quack(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None) -> bool:
    """A product QuACK's kernels run as the warm-up built them: ``a`` and ``out`` row-major, their rows possibly
    apart by more than their width, ``b`` either way, non-empty."""
    return (
        a.dtype in _QUACK_DTYPES
        and b.dtype == a.dtype
        and a.dim() == 2
        and a.numel() > 0
        and b.numel() > 0
        and a.stride(1) == 1
        and _tma_aligned(a)
        and _tma_aligned(b)
        and (out is None or (out.dtype == a.dtype and out.stride(1) == 1 and _tma_aligned(out)))
    )


@functools.cache
def _silu_glu_gemm(tile: QuackTile):
    """QuACK's GEMM on ``tile`` with glu_epilogue's epilogue, called as ``(a, b, out, gate, hidden)``."""
    # quack reads QUACK_CACHE_DIR at import, which the run setup anchors before any kernel runs.
    from halo.kernels.glu_epilogue import silu_glu_up  # noqa: PLC0415 — QuACK's stack, imported after the cache anchor

    def run(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, gate: torch.Tensor, hidden: torch.Tensor) -> None:
        # The epilogue's frontend takes b as [n, k].
        silu_glu_up.gemm(
            a,
            b.t(),
            out,
            epi_args={"gate": gate, "hidden": hidden},
            tile_M=tile.tile_m,
            tile_N=tile.tile_n,
            cluster_M=tile.cluster_m,
            cluster_N=tile.cluster_n,
            pingpong=tile.pingpong,
        )

    return run


def _glu_tile(rows: int, n: int, k: int) -> QuackTile | None:
    return _at_rows(_GLU_TABLE.get((n, k), ()), rows)


def _quack_product(tile: QuackTile, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None, beta: float):
    gemm = _quack_gemm(tile)
    if out is None or beta == 0.0:
        # No addend: the epilogue never reads ``out``, whose memory may hold anything.
        out = torch.empty(a.shape[0], b.shape[1], device=a.device, dtype=a.dtype) if out is None else out
        gemm(a, b, out, None)
    else:
        # A tile reads its stretch of ``out`` before writing it, so the output can be its own addend; the epilogue adds
        # it in fp32, where QuACK's add-to-output store would round the product to the output's dtype first.
        gemm(a, b, out, out, beta=beta)
    return out


def projection_product(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None, beta: float = 1.0
) -> torch.Tensor:
    """``a @ b`` for ``a`` ``[m, k]`` and ``b`` ``[k, n]``, or, given ``out`` ``[m, n]``, ``a @ b + beta * out``
    written over it, at ``beta`` 0 without reading it; returns the result, from an fp32 sum. cuBLAS and a pinned
    algorithm round it as cuBLAS's in-place ``addmm_`` does, which at ``beta`` 1 rounds the product before adding
    ``out``; a QuACK tile rounds it once. A row-major ``b`` is the weight as stored, its rows possibly apart by more
    than its width."""
    kernel = None
    if a.is_cuda and b.dim() == 2 and uses_projection_gemm() and _on_table_gpu(a.device.index):
        kernel = _kernel(a.shape[0], b.shape[1], b.shape[0], b.stride(1) == 1)
    if isinstance(kernel, LtConfig) and takes_pinned(a, b, out):
        return pinned_product(a, b, kernel, out, beta)
    if isinstance(kernel, QuackTile) and _takes_quack(a, b, out):
        return _quack_product(kernel, a, b, out, beta)
    if out is None:
        return torch.mm(a, b)
    return out.addmm_(a, b, beta=beta)


def projection_glu_product(
    a: torch.Tensor, b: torch.Tensor, gate: torch.Tensor, hidden: torch.Tensor
) -> torch.Tensor | None:
    """``up = a @ b`` for bf16 ``a`` ``[m, k]`` and a transposed weight ``b`` ``[k, n]``, from an fp32 sum rounded
    once, with the SiLU GLU of ``gate`` and ``up`` written over ``hidden``, both ``[m, n]`` and row-major, their rows
    possibly apart by more than their width: fused_glu's SiLU combine of the two, bit for bit. ``None``, with nothing
    written, where no tile of ``_GLU_TABLE`` runs it at ``m`` rows or an operand is laid out other than the warm-up
    built for, so the caller runs the product and the combine apart."""
    tile = None
    if a.is_cuda and a.dtype == torch.bfloat16 and b.dim() == 2 and uses_projection_gemm():
        tile = _glu_tile(a.shape[0], b.shape[1], b.shape[0]) if _on_table_gpu(a.device.index) else None
    shape = (a.shape[0], b.shape[1])
    if (
        tile is None
        or b.stride(0) != 1
        or not _takes_quack(a, b, None)
        or any(
            t.shape != shape or t.dtype != a.dtype or t.device != a.device or t.stride(1) != 1 or not _tma_aligned(t)
            for t in (gate, hidden)
        )
    ):
        return None
    up = torch.empty(shape, device=a.device, dtype=a.dtype)
    _silu_glu_gemm(tile)(a, b, up, gate, hidden)
    return up


def warm_projection_gemm_kernels(device: torch.device, dtype: torch.dtype, widths: set[int]) -> None:
    """Build and load the kernel of each table entry whose output width and inner size are both among ``widths``, a
    model's projection widths: a pinned algorithm checked and run once at its first row count, a QuACK tile compiled
    for each epilogue (none, the output added, the output scaled and added) over the layout it runs, and in bf16 each
    tile of ``_GLU_TABLE`` with the GLU's epilogue where the fused GLU is on. Rank-local, and draws nothing."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if not (uses_projection_gemm() and _on_table_gpu(index)):
        return
    for (n, k, stored), entries in _TABLE.items():
        if n not in widths or k not in widths:
            continue
        weight = torch.zeros((k, n) if stored else (n, k), device=device, dtype=dtype)
        b = weight if stored else weight.t()
        for rows, kernel in entries:
            a = torch.zeros(rows, k, device=device, dtype=dtype)
            if isinstance(kernel, LtConfig):
                pinned_product(a, b, kernel, pinned_product(a, b, kernel), 2.0)
            elif isinstance(kernel, QuackTile):
                out = _quack_product(kernel, a, b, None, 1.0)
                _quack_product(kernel, a, b, out, 1.0)
                _quack_product(kernel, a, b, out, 2.0)
    # HALO_FUSED_GLU=0 runs no GLU kernel, so none is built either.
    if dtype != torch.bfloat16 or not fused_glu_enabled():
        return
    for (n, k), entries in _GLU_TABLE.items():
        if n not in widths or k not in widths:
            continue
        b = torch.zeros(n, k, device=device, dtype=dtype).t()
        for rows, tile in entries:
            if tile is not None:
                gate = torch.zeros(rows, n, device=device, dtype=dtype)
                a = torch.zeros(rows, k, device=device, dtype=dtype)
                _silu_glu_gemm(tile)(a, b, torch.empty_like(gate), gate, torch.empty_like(gate))
