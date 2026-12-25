"""
Stable compiler/runtime ABI metadata shared by LLVM compilation and caching.
"""

RUNTIME_ABI_VERSION = (3, 22)
RUNTIME_ABI_TAG = "propaq-core-runtime/3.22"

RUNTIME_API_FIELDS = (
    "scalar_constant",
    "scalar_parameter",
    "scalar_add",
    "scalar_mul",
    "scalar_div",
    "scalar_conj",
    "scalar_sin",
    "scalar_cos",
    "scalar_sqrt",
    "scalar_powi",
    "scalar_component",
    "expansion_empty",
    "expansion_single",
    "expansion_add",
    "expansion_scale",
    "expansion_product",
    "expansion_adjoint",
    "emit_expansion",
    "scalar_real_part",
    "scalar_imag_part",
    "fail",
    "expansion_from_buffer",
)
