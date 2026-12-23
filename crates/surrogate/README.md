# propaq-surrogate

This crate builds symbolic readouts on the propagation engines.
`propagation` constructs complex scalar tapes on the hash partition engine.
`build` does the same on the older engine, which stays as a baseline. `model`
evaluates and saves the tapes, and `reporting` defines gate and truncation
records. Use these components
through the Python interface of propaq.
