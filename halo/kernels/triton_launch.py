"""Triton launches without ``JITFunction.run``'s per-call bookkeeping, which re-reads Triton's knobs and rebuilds the
cache key and launch metadata on every call: about 30 µs of host time per launch on an AMD EPYC 7R13, where a step of a
short sequence is bound by the host. :func:`launch` binds the arguments with the kernel's own binder, so each call is
specialized as ``run`` would specialize it, and sends a specialization it has launched before straight to the compiled
kernel's launcher, about 7 µs."""

from __future__ import annotations

from triton import knobs
from triton.runtime.driver import driver
from triton.runtime.jit import JITFunction

# (kernel, device, specialization, options) -> the compiled kernel ``run`` returned for them.
_compiled: dict[tuple, object] = {}


def launch(kernel: JITFunction, grid: tuple[int, ...], *args, **kwargs) -> None:
    """``kernel[grid](*args, **kwargs)``. The first call of each specialization, and every call while a launch hook
    or a pre-run hook is registered, goes through ``run``, which compiles or loads the kernel and calls the hooks, and
    so does each call of a kernel that Triton's interpreter (``TRITON_INTERPRET=1``) made, which has no JIT caches."""
    if not isinstance(kernel, JITFunction):
        kernel[grid](*args, **kwargs)
        return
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
