"""An installed wheel builds a user basis with only cargo, from outside the repo.

Set `PROPAQ_TEST_WHEEL` to a wheel file. The test makes a fresh venv, installs
the wheel, and runs a script from an empty directory. The script builds the
Z4 basis from the packaged core (with and without surrogate classes) and round-trips a complex term file.
Without the variable the test skips.
"""

import os
import shutil
import site
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

WHEEL = os.environ.get("PROPAQ_TEST_WHEEL")

SCRIPT = textwrap.dedent(
    """
    import os, sys
    from pathlib import Path
    import propaq
    from propaq.compiler import build
    from weyl_basis import Weyl

    assert os.environ["EXPECT_VENV"] in propaq.__file__, propaq.__file__
    src = build.source_dir()
    bundle = Path(propaq.__file__).parent / "rust_sources"
    assert src == bundle, (src, bundle)
    assert Path.cwd().resolve() not in Path(propaq.__file__).resolve().parents
    mod = Weyl.compile()
    t = mod.Term([0x1], 2)
    ts = mod.TermSum()
    ts.add(t, 1 + 2j)
    ts.save("z.gz")
    assert mod.TermSum.from_file("z.gz")[t] == 1 + 2j
    # The surrogate crate is packaged too.
    smod = Weyl.compile(surrogate=True)
    assert hasattr(smod, "SurrogatePropagator") and hasattr(smod, "SurrogateModel")
    from math import cos
    from propaq import BasisNoise, Circuit, Dirac, Parameter, Pauli, Propagator, Rotation, SurrogatePropagator
    observable = Dirac(3, n_units=2)
    circuit = Circuit([Rotation(Dirac(9, n_units=2), 0.7)])
    result = Propagator(basis=Dirac, n_threads=1, pin_threads=False).expectation_value(
        observable, circuit, initial_state=1
    )
    assert abs(result.expectation_value - cos(0.35) ** 2) < 1e-12
    phased = Circuit([
        Rotation(Dirac(9, n_units=2), 0.4),
        Rotation(Dirac(9, n_units=2), Parameter(0), generator_phase=-1j),
    ])
    builder = SurrogatePropagator(basis=Dirac, n_threads=1)
    model = builder.build(observable, phased, initial_state=1)
    for angle in (0, 0.7, 1.2):
        expected = (1 + cos(0.4) * cos(angle)) / 2
        assert abs(model.evaluate([angle]) - expected) < 1e-12
    builder = SurrogatePropagator(basis=Weyl, noise=BasisNoise(0.25), n_threads=1)
    model = builder.build(Weyl(4, n_units=1), Circuit([[]]))
    assert abs(model.evaluate([]) - 0.75) < 1e-12
    term = Pauli(2, n_units=1)
    circuit = Circuit([Rotation(Pauli(1, n_units=1), 0.7)])
    prop = Propagator(basis=Pauli, n_threads=1, pin_threads=False)
    assert prop._inputs(term, circuit)[1].dtype == "float64"
    assert abs(prop.expectation_value(term, circuit).expectation_value - cos(0.7)) < 1e-12
    class IdentityNoise:
        def damping_factor_term(self, kind, words, n_units, weight):
            assert kind == 0
            return 1.0
    prop = Propagator(basis=Pauli, noise=IdentityNoise(), n_threads=1, pin_threads=False)
    assert abs(prop.expectation_value(term, Circuit([[]])).expectation_value - 1) < 1e-12
    Path("noisy_basis.py").write_text(
        "from propaq import Pauli\\n"
        "from propaq.math import sqrt\\n"
        "class Noisy(Pauli):\\n"
        "    def noise(self, strength):\\n"
        "        if self.bits[0] == 1:\\n"
        "            return sqrt(1 - strength) * self\\n"
        "        if self.bits[1] == 1:\\n"
        "            return (1 - strength) * self + strength * self.with_bits(self.bits ^ 2)\\n"
        "        return self\\n"
    )
    sys.path.insert(0, str(Path.cwd()))
    from noisy_basis import Noisy
    prop = Propagator(basis=Noisy, noise=BasisNoise(0.25), n_threads=1, pin_threads=False)
    result = prop.expectation_value(Noisy(2, n_units=1), Circuit([[]]), initial_state=1)
    assert abs(result.expectation_value + 0.5) < 1e-12
    symbolic = Circuit([Rotation(Pauli(1, n_units=1), Parameter(0))])
    builder = SurrogatePropagator(basis=Pauli, n_threads=1)
    model = builder.build(Pauli(2, n_units=1), symbolic)
    assert abs(model.evaluate([0.7]) - cos(0.7)) < 1e-12
    framed = Propagator(basis=Pauli, clifford_frame=True, n_threads=1, pin_threads=False)
    assert abs(framed.expectation_value(Pauli(2, n_units=1), symbolic.bind([0.7])).expectation_value - cos(0.7)) < 1e-12
    print("OK", build.core_path(src), build.surrogate_path(src))
    """
)


SCRIPT = (
    "from pathlib import Path\nPath('weyl_basis.py').write_text("
    + repr((Path(__file__).resolve().parents[1] / "basis_examples.py").read_text())
    + ")\nimport sys\nsys.path.insert(0, str(Path.cwd()))\n"
    + SCRIPT
)


@pytest.mark.skipif(
    not WHEEL or shutil.which("cargo") is None, reason="needs PROPAQ_TEST_WHEEL and cargo"
)
def test_wheel_builds_user_basis_with_packaged_core(tmp_path):
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)
    py = venv / "bin" / "python"
    subprocess.run(
        [str(py), "-m", "pip", "install", "--no-deps", "--force-reinstall", WHEEL],
        check=True,
        capture_output=True,
        env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PIP_TARGET")},
    )
    packages = subprocess.check_output(
        [str(py), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
    ).strip()
    (Path(packages) / "test-dependencies.pth").write_text("\n".join(site.getsitepackages()) + "\n")
    work = tmp_path / "elsewhere"
    work.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("PROPAQ_SOURCE_DIR", "PYTHONPATH")}
    env["EXPECT_VENV"] = str(venv)
    env["PROPAQ_CACHE_DIR"] = str(tmp_path / "cache")
    r = subprocess.run(
        [str(py), "-P", "-c", SCRIPT], cwd=work, env=env, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr[-3000:]
    assert "OK" in r.stdout and "rust_sources" in r.stdout and "surrogate" in r.stdout
