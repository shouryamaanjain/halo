"""Triton launches without ``JITFunction.run``'s per-call bookkeeping, which re-reads Triton's knobs and rebuilds the
cache key and launch metadata on every call: about 30 µs of host time per launch on an AMD EPYC 7R13, where a step of a
short sequence is bound by the host. :func:`launch` sends a specialization it launched before straight to the compiled
kernel's launcher, about 7 µs, and a kernel :func:`waits_on_grid` marks with programmatic dependent launch."""

from __future__ import annotations

import ast
import inspect
import textwrap

from triton import knobs
from triton.runtime.driver import driver
from triton.runtime.jit import JITFunction

from halo.env import env_flag

# (kernel, device, specialization, options) -> the compiled kernel ``run`` returned for them.
_compiled: dict[tuple, object] = {}
# The kernels whose first statement waits for the grid before them (waits_on_grid).
_waiting_kernels: set[JITFunction] = set()


def uses_dependent_launch() -> bool:
    """``HALO_DEPENDENT_LAUNCH`` (default on): :func:`launch` sends each kernel :func:`waits_on_grid` marked with
    programmatic dependent launch. Read per launch, so the warm-up builds what the steps launch."""
    return env_flag("HALO_DEPENDENT_LAUNCH", True)


def waits_on_grid(kernel: JITFunction) -> JITFunction:
    """Mark ``kernel``, whose first statement past its docstring is ``gdc_wait()``, for programmatic dependent launch:
    the device then readies its launch while the kernel before it in the stream still runs, and ``gdc_wait`` holds
    every program until that kernel finished and its writes are visible. Between two dependent kernels on the H100
    that saves about 1.8 µs a launch, and about 2 µs of the 10 µs more each launch takes while a copy from pinned host
    memory runs. Raises where the first statement is anything else."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(kernel.fn)))
    body = tree.body[0].body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    first = body[0].value if body and isinstance(body[0], ast.Expr) else None
    if not (isinstance(first, ast.Call) and isinstance(first.func, ast.Name) and first.func.id == "gdc_wait"):
        raise ValueError(f"{kernel.fn.__name__} must call gdc_wait() first to launch before the kernel ahead ends.")
    _waiting_kernels.add(kernel)
    return kernel


def launch(kernel: JITFunction, grid: tuple[int, ...], *args, **kwargs) -> None:
    """``kernel[grid](*args, **kwargs)``. The first call of each specialization, and every call while a launch hook
    or a pre-run hook is registered, goes through ``run``, which compiles or loads the kernel and calls the hooks, and
    so does each call of a kernel that Triton's interpreter (``TRITON_INTERPRET=1``) made, which has no JIT caches.
    A kernel :func:`waits_on_grid` marked launches with programmatic dependent launch (``launch_pdl``)."""
    if not isinstance(kernel, JITFunction):
        kernel[grid](*args, **kwargs)
        return
    if kernel in _waiting_kernels and uses_dependent_launch():
        kwargs["launch_pdl"] = True
    device = driver.active.get_current_device()
    bound_args, specialization, options = kernel.device_caches[device][4](*args, **kwargs)
    key = (kernel, device, *specialization, *options.items())
    compiled = _compiled.get(key)
    runtime = knobs.runtime
    if compiled is None or kernel.pre_run_hooks or runtime.launch_enter_hook.calls or runtime.launch_exit_hook.calls:
        _compiled[key] = kernel[grid](*args, **kwargs)
        return
    compiled.run(
        grid[0],
        grid[1] if len(grid) > 1 else 1,
        grid[2] if len(grid) > 2 else 1,
        driver.active.get_current_stream(device),
        compiled.function,
        compiled.packed_metadata,
        None,
        None,
        None,
        *bound_args.values(),
    )
