"""The SiLU GLU of a gate and an up projection in the up projection's GEMM, on QuACK's SM90 kernel: each tile of
``up = a @ b`` reads the gate's tile and writes ``gate * sigmoid(gate) * up`` beside ``up``, in the instructions
fused_glu's Triton kernel runs on the stored bf16 ``up``, so the combine's output matches that kernel's bit for bit, and
the forward drops that kernel's launch and its read of ``up``. Imported where QuACK is, after the run setup anchors
QuACK's cache."""

from cutlass import Float32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.ops import TileLoad

# fused_glu's SiLU combine over bf16 inputs as Triton compiles it: the gate subtracted from zero, times log2(e),
# ex2.approx without flushing subnormals, plus one, div.full of one by that, times the gate, times up. Here up is the
# accumulator rounded to bf16, as the GEMM stores it and the kernel reads it back. Inline PTX keeps these instructions:
# no contraction into an FMA and no flush to zero, which the compiler's own arithmetic may apply.
_SILU_GLU_PTX = """{
.reg .b16 glu_rounded;
.reg .f32 glu_up, glu_zero, glu_one, glu_exponent, glu_power, glu_denominator, glu_sigmoid, glu_activated;
cvt.rn.bf16.f32 glu_rounded, $2;
cvt.f32.bf16 glu_up, glu_rounded;
mov.f32 glu_zero, 0f00000000;
sub.f32 glu_exponent, glu_zero, $1;
mul.f32 glu_exponent, glu_exponent, 0f3FB8AA3B;
ex2.approx.f32 glu_power, glu_exponent;
add.f32 glu_denominator, glu_power, 0f3F800000;
mov.f32 glu_one, 0f3F800000;
div.full.f32 glu_sigmoid, glu_one, glu_denominator;
mul.f32 glu_activated, glu_sigmoid, $1;
mul.f32 $0, glu_activated, glu_up;
}"""


@dsl_user_op
def _silu_glu(gate: Float32, acc: Float32, *, loc=None, ip=None) -> Float32:
    """The SiLU GLU of one gate element and the bf16 rounding of one accumulator element, in fp32."""
    operands = [Float32(value).ir_value(loc=loc, ip=ip) for value in (gate, acc)]
    # Pure arithmetic: side-effect free, so the compiler may schedule it as it schedules its own.
    return Float32(
        llvm.inline_asm(T.f32(), operands, _SILU_GLU_PTX, "=f,f,f", has_side_effects=False, is_align_stack=False)
    )


@gemm_epilogue(outputs=("hidden",), ops={"gate": TileLoad("gate")})
def silu_glu_up(acc, gate):
    """``up``, the accumulator as the GEMM stores it, and ``hidden``, the SiLU GLU of the gate's tile and ``up``, each
    rounded to its tensor's dtype as the GEMM rounds its output."""
    return {"D": acc, "hidden": _silu_glu(gate, acc)}
