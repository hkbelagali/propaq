# Examples

These folders match the topics in the [tutorials](../docs/tutorials/index.md).

- [Propagation](propagation) covers first calculations, basis comparisons, and custom gates.
- [Truncation and noise](truncation_and_noise) covers truncation pipelines, circuit noise, and compiled policies.
- [Parameterized circuits](parameterized_circuits) covers surrogate evaluation, persistence, and complex symbolic operators.
- [Extrapolation](extrapolation) covers zero-cutoff and zero-noise estimates.
- [Results](results) covers term files and streaming.
- [Bases and states](bases_and_states) covers custom bases, hybrid simulation, and a mean-field quantum fluid model.

Install the example dependencies from the repository root.

```sh
pip install -e '.[examples]'
```

Run all notebooks and Python scripts under the memory guard.

```sh
python scripts/run_examples.py
```

To select one example, pass its path.

```sh
python scripts/run_examples.py examples/propagation/01_getting_started.ipynb
```