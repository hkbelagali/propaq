# `propaq.compiler`

The compiler lowers the methods of a basis through xDSL to LLVM. The
propagators call the compiler automatically. Call it directly to check a basis
definition or to inspect its compiled form.

See the [compiler architecture](../architecture/compiler.md).

::: propaq.compiler
    options:
      members:
        - compile_basis
        - BasisCompileError
