"""cuBLASLt GEMMs on one algorithm the caller names by its configuration, for shapes where cuBLAS's own pick runs slower:
``a @ b``, or ``a @ b + beta * out`` written over ``out``, in bf16 or fp16 from an fp32 sum. cuBLASLt rounds it as
cuBLAS's in-place ``addmm_`` does: once, except that at ``beta`` 1 it rounds the product before adding ``out``. The
library is the one torch loaded. A configuration it does not take, or one needing a workspace or splitting the sum,
raises where it is first checked for a shape, which the caller's warm-up does."""

from __future__ import annotations

import ctypes
import dataclasses
import functools

import torch

# cublasComputeType_t and cudaDataType_t.
_COMPUTE_32F = 68
_SCALE_32F = 0
_DATA_TYPES = {torch.bfloat16: 14, torch.float16: 2}
# cublasLtMatmulDescAttributes_t's operations on A and B, and cublasOperation_t.
_TRANSA, _TRANSB = 3, 4
_OP_N, _OP_T = 0, 1
# cublasLtMatmulAlgoConfigAttributes_t, with each value's C type.
_CONFIG_ATTRIBUTES = (
    ("tile", 1, ctypes.c_uint32),
    ("splitk", 2, ctypes.c_uint32),
    ("reduction", 3, ctypes.c_uint32),
    ("swizzle", 4, ctypes.c_uint32),
    ("custom", 5, ctypes.c_uint32),
    ("stages", 6, ctypes.c_uint32),
    ("inner", 7, ctypes.c_uint16),
    ("cluster", 8, ctypes.c_uint16),
)
# The alignment cuBLASLt's algorithms assume of each operand's address, its heuristics' default.
_ALIGNMENT = 256


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _CheckResult(ctypes.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspace_size", ctypes.c_size_t),
        ("state", ctypes.c_int),
        ("waves_count", ctypes.c_float),
        ("reserved", ctypes.c_int * 4),
    ]


@dataclasses.dataclass(frozen=True)
class LtConfig:
    """A cuBLASLt algorithm by its id and the configuration attributes ``cublasLtMatmulAlgoConfigGetAttribute`` reads off
    a heuristic's result."""

    algo: int
    tile: int
    stages: int
    swizzle: int = 0
    custom: int = 0
    inner: int = 0
    cluster: int = 0
    splitk: int = 1
    reduction: int = 0


@functools.cache
def _library() -> ctypes.CDLL:
    # torch's CUDA library links cuBLASLt, so its name finds the copy the process holds.
    return ctypes.CDLL(f"libcublasLt.so.{torch.version.cuda.split('.')[0]}")


def _check(status: int, call: str) -> None:
    if status != 0:
        raise RuntimeError(f"cuBLASLt's {call} returned status {status}.")


@functools.cache
def _handle(device: int) -> ctypes.c_void_p:
    handle = ctypes.c_void_p()
    with torch.cuda.device(device):
        _check(_library().cublasLtCreate(ctypes.byref(handle)), "cublasLtCreate")
    return handle


def _layout(dtype: torch.dtype, rows: int, cols: int, leading: int) -> ctypes.c_void_p:
    """A column-major ``rows`` x ``cols`` matrix whose columns lie ``leading`` elements apart."""
    layout = ctypes.c_void_p()
    _check(
        _library().cublasLtMatrixLayoutCreate(
            ctypes.byref(layout),
            _DATA_TYPES[dtype],
            ctypes.c_uint64(rows),
            ctypes.c_uint64(cols),
            ctypes.c_int64(leading),
        ),
        "cublasLtMatrixLayoutCreate",
    )
    return layout


class _Shape:
    """The matmul and matrix descriptors of one GEMM shape. Row-major ``out[m, n] = a[m, k] @ b[k, n]`` is column-major
    ``out.T = b.T @ a.T``, so cuBLASLt's A is ``b``: as stored (``[k, n]`` row-major) it is column-major ``[n, k]``, and
    as a transposed ``[n, k]`` weight it is column-major ``[k, n]`` taken transposed."""

    def __init__(self, m: int, n: int, k: int, stored: bool, dtype: torch.dtype):
        library = _library()
        self.name = f"{m} x {k} by {k} x {n} {dtype}"
        self.kind = _DATA_TYPES[dtype]
        self.desc = ctypes.c_void_p()
        _check(library.cublasLtMatmulDescCreate(ctypes.byref(self.desc), _COMPUTE_32F, _SCALE_32F), "DescCreate")
        for attribute, operation in ((_TRANSA, _OP_N if stored else _OP_T), (_TRANSB, _OP_N)):
            value = ctypes.c_int32(operation)
            _check(
                library.cublasLtMatmulDescSetAttribute(
                    self.desc, attribute, ctypes.byref(value), ctypes.c_size_t(ctypes.sizeof(value))
                ),
                "MatmulDescSetAttribute",
            )
        self.weight = _layout(dtype, n, k, n) if stored else _layout(dtype, k, n, k)
        self.rows = _layout(dtype, k, m, k)
        self.out = _layout(dtype, n, m, n)


@functools.cache
def _shape(m: int, n: int, k: int, stored: bool, dtype: torch.dtype) -> _Shape:
    return _Shape(m, n, k, stored, dtype)


def _config_of(algo: _Algo) -> LtConfig:
    values = {}
    for name, attribute, ctype in (("algo", 0, ctypes.c_int32), *_CONFIG_ATTRIBUTES):
        value, written = ctype(), ctypes.c_size_t()
        _check(
            _library().cublasLtMatmulAlgoConfigGetAttribute(
                ctypes.byref(algo),
                attribute,
                ctypes.byref(value),
                ctypes.c_size_t(ctypes.sizeof(value)),
                ctypes.byref(written),
            ),
            "MatmulAlgoConfigGetAttribute",
        )
        values[name] = value.value
    return LtConfig(**values)


def _checked(device: int, shape: _Shape, config: LtConfig) -> tuple[_Algo, int]:
    """``config`` as an algorithm cuBLASLt checked for ``shape``, and the bytes of workspace it needs; raises where the
    library does not take it, an id it lacks among them."""
    library, handle, kind = _library(), _handle(device), shape.kind
    algo, result = _Algo(), _CheckResult()
    status = library.cublasLtMatmulAlgoInit(
        handle, _COMPUTE_32F, _SCALE_32F, kind, kind, kind, kind, config.algo, ctypes.byref(algo)
    )
    for name, attribute, ctype in _CONFIG_ATTRIBUTES:
        if status != 0:
            break
        value = ctype(getattr(config, name))
        status = library.cublasLtMatmulAlgoConfigSetAttribute(
            ctypes.byref(algo), attribute, ctypes.byref(value), ctypes.c_size_t(ctypes.sizeof(value))
        )
    if status == 0:
        layouts = (shape.weight, shape.rows, shape.out, shape.out)
        status = library.cublasLtMatmulAlgoCheck(
            handle, shape.desc, *layouts, ctypes.byref(algo), ctypes.byref(result)
        )
    if status != 0 or result.state != 0:
        raise ValueError(
            f"cuBLASLt {library.cublasLtGetVersion()} does not take {config} for a {shape.name} GEMM (status {status}, "
            f"state {result.state})."
        )
    return algo, result.workspace_size


@functools.cache
def _algo(device: int, shape: _Shape, config: LtConfig) -> _Algo:
    """``config`` as an algorithm cuBLASLt checked for ``shape``; raises where it does not take it, or where it needs a
    workspace or splits the sum, whose order would then vary with the split."""
    if config.splitk != 1 or config.reduction:
        raise ValueError(f"{config} splits the sum: pin one that does not.")
    algo, workspace = _checked(device, shape, config)
    if workspace:
        raise ValueError(f"{config} needs a {workspace}-byte workspace, which pinned GEMMs do not hold.")
    return algo


def heuristic_configs(
    device: torch.device, m: int, n: int, k: int, stored: bool, dtype: torch.dtype, count: int = 32
) -> list[LtConfig]:
    """The configurations cuBLASLt's heuristic offers for the shape, in its order, that need no workspace and split no
    sum: the ones a pinned configuration is picked from by timing them."""
    library, shape, handle = _library(), _shape(m, n, k, stored, dtype), _handle(device.index)
    preference = ctypes.c_void_p()
    _check(library.cublasLtMatmulPreferenceCreate(ctypes.byref(preference)), "MatmulPreferenceCreate")
    try:
        results, returned = (_CheckResult * count)(), ctypes.c_int()
        _check(
            library.cublasLtMatmulAlgoGetHeuristic(
                handle,
                shape.desc,
                shape.weight,
                shape.rows,
                shape.out,
                shape.out,
                preference,
                count,
                results,
                ctypes.byref(returned),
            ),
            "MatmulAlgoGetHeuristic",
        )
    finally:
        library.cublasLtMatmulPreferenceDestroy(preference)
    configs = [_config_of(result.algo) for result in results[: returned.value] if result.state == 0]
    # Allowed no workspace, the heuristic still offers algorithms whose check asks for a few bytes of it.
    return [
        config
        for config in configs
        if config.splitk == 1 and not config.reduction and not _checked(device.index, shape, config)[1]
    ]


def _aligned(t: torch.Tensor) -> bool:
    return t.data_ptr() % _ALIGNMENT == 0


def takes_pinned(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None) -> bool:
    """Whether :func:`pinned_product` runs these operands: ``a`` row-major, ``b`` row-major or a row-major weight
    transposed, ``out`` row-major, one CUDA device and dtype, every address on cuBLASLt's alignment."""
    if not (a.is_cuda and a.dtype in _DATA_TYPES and b.dtype == a.dtype and b.device == a.device):
        return False
    if a.dim() != 2 or b.dim() != 2 or not a.is_contiguous() or not _aligned(a) or not _aligned(b):
        return False
    if not (b.is_contiguous() or b.t().is_contiguous()):
        return False
    return out is None or (out.is_contiguous() and out.dtype == a.dtype and _aligned(out))


def pinned_product(
    a: torch.Tensor, b: torch.Tensor, config: LtConfig, out: torch.Tensor | None = None, beta: float = 1.0
) -> torch.Tensor:
    """``a @ b`` for ``a`` ``[m, k]`` and ``b`` ``[k, n]``, or, given ``out`` ``[m, n]``, ``a @ b + beta * out`` written
    over it, on cuBLASLt's algorithm ``config``; returns the result. The operands must pass :func:`takes_pinned`."""
    m, k = a.shape
    n = b.shape[1]
    shape = _shape(m, n, k, b.is_contiguous(), a.dtype)
    algo = _algo(a.device.index, shape, config)
    if out is None:
        out = torch.empty(m, n, device=a.device, dtype=a.dtype)
        beta = 0.0
    alpha, scale = ctypes.c_float(1.0), ctypes.c_float(beta)
    stream = torch.cuda.current_stream(a.device).cuda_stream
    _check(
        _library().cublasLtMatmul(
            _handle(a.device.index),
            shape.desc,
            ctypes.byref(alpha),
            ctypes.c_void_p(b.data_ptr()),
            shape.weight,
            ctypes.c_void_p(a.data_ptr()),
            shape.rows,
            ctypes.byref(scale),
            ctypes.c_void_p(out.data_ptr()),
            shape.out,
            ctypes.c_void_p(out.data_ptr()),
            shape.out,
            ctypes.byref(algo),
            None,
            ctypes.c_size_t(0),
            ctypes.c_void_p(stream),
        ),
        "cublasLtMatmul",
    )
    return out
