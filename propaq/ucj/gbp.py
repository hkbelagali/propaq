"""Gaussian-branch propagation (GBP) for multi-layer UCJ circuits.

A UCJ circuit with L layers applies, for mu = 1..L,

    u_mu^dag, then exp(i J_mu), then u_mu,

and then an optional final orbital rotation F (ffsim convention). Here u_mu is a
spin-balanced orbital rotation and J_mu = 1/2 sum_{uv} j_uv n_u n_v is a Jastrow
operator on the 2*norb spin orbitals (index u = sigma*norb + p, alpha first).

The last Jastrow layer is handled exactly in the Heisenberg picture
(arXiv:2607.21337, Lemmas 1-3). The earlier layers use Schrodinger-picture
propagation. Each Jastrow layer is split into Gaussian branches by the rule

    exp(i t n_u n_v) = exp(i t/4) exp(-i t/4 Z_u) exp(-i t/4 Z_v)
                       [cos(t/4) + i sin(t/4) Z_u Z_v],      Z = 1 - 2n = exp(i pi n).

So exp(i J) = s * D * sum_v c_v Z^v, where D is a diagonal Gaussian and Z^v a
parity string. Every branch maps a Slater determinant to a Slater determinant.
The state after layers 1..L-1 is a sum of non-orthogonal determinants. Branches
with |coefficient| below a cutoff are dropped. The energy is the Rayleigh quotient
of the truncated state, so it is an upper bound to the ground-state energy for
every cutoff, and it is exact when no branch is dropped.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    import ffsim

__all__ = [
    "DetExpansion",
    "FinalLayerEvaluator",
    "JastrowBranches",
    "UCJCircuit",
    "UCJLayer",
    "gbp_energy",
    "jastrow_branches",
    "propagate_layers",
]


# --------------------------------------------------------------------------------------
# Circuit description
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class UCJLayer:
    """One UCJ layer with orbital rotation u and spin-orbital Jastrow j."""

    orbital_rotation: np.ndarray
    jastrow: np.ndarray

    def eta_theta(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (eta, theta) with J = sum_u eta_u n_u + sum_{u<v} theta_uv n_u n_v.

        theta is symmetric with a zero diagonal.
        """
        j = 0.5 * (self.jastrow + self.jastrow.T)
        eta = 0.5 * np.diag(j).copy()
        theta = j.copy()
        np.fill_diagonal(theta, 0.0)
        return eta, theta


@dataclass(frozen=True)
class UCJCircuit:
    """A spin-balanced UCJ circuit applied to the Hartree-Fock determinant."""

    norb: int
    nelec: tuple[int, int]
    layers: tuple[UCJLayer, ...]
    final_orbital_rotation: np.ndarray | None = None

    @classmethod
    def from_ffsim(cls, op: ffsim.UCJOpSpinBalanced, nelec: tuple[int, int]) -> UCJCircuit:
        """Build from an ffsim.UCJOpSpinBalanced without importing ffsim.

        Orbital arrays can share memory with `op`. The Jastrow arrays are new.
        """
        norb = op.norb
        layers = []
        for (aa, ab), u in zip(op.diag_coulomb_mats, op.orbital_rotations, strict=True):
            # ffsim reads only the upper triangle of the same-spin matrix.
            aa = np.triu(aa) + np.triu(aa, 1).T
            jso = np.block([[aa, ab], [ab.T, aa]]).astype(float)
            layers.append(UCJLayer(np.asarray(u, dtype=complex), jso))
        final = op.final_orbital_rotation
        return cls(
            norb,
            (int(nelec[0]), int(nelec[1])),
            tuple(layers),
            None if final is None else np.asarray(final, dtype=complex),
        )


# --------------------------------------------------------------------------------------
# Jastrow -> Gaussian branches
# --------------------------------------------------------------------------------------


@dataclass
class JastrowBranches:
    """exp(i J) = scalar * diag-Gaussian(diag) * sum_b coeffs[b] * Z^{masks[b]}.

    diag holds exp(i a_u) for the Gaussian exp(i sum_u a_u n_u).
    masks is a boolean array (n_branches, n_modes).
    dropped_l1 is the summed |coefficient| of branches dropped during enumeration.
    """

    scalar: complex
    diag: np.ndarray
    masks: np.ndarray
    coeffs: np.ndarray
    dropped_l1: float = 0.0
    n_pairs: int = 0

    @property
    def l1(self) -> float:
        """Return the sum of the absolute branch coefficients."""
        return float(np.abs(self.coeffs).sum())


def jastrow_branches(
    jastrow: np.ndarray,
    eps: float = 0.0,
    max_branches: int | None = None,
    pair_tol: float = 0.0,
) -> JastrowBranches:
    """Expand exp(i J) into parity branches, merging equal parity patterns.

    Pairs are processed in order of decreasing |theta|. A partial branch is dropped
    when its |coefficient| falls to eps or below. Later factors have modulus <= 1,
    so a dropped branch would end with |coefficient| <= eps before merging.
    """
    layer = UCJLayer(np.eye(1), np.asarray(jastrow, dtype=float))
    eta, theta = layer.eta_theta()
    m = theta.shape[0]
    iu, iv = np.triu_indices(m, 1)
    t = theta[iu, iv]
    keep = np.abs(t) > pair_tol
    iu, iv, t = iu[keep], iv[keep], t[keep]
    order = np.argsort(-np.abs(t))
    iu, iv, t = iu[order], iv[order], t[order]

    phi = np.zeros(m)
    np.add.at(phi, iu, t / 4)
    np.add.at(phi, iv, t / 4)
    scalar = complex(np.exp(-1j * t.sum() / 4))
    diag = np.exp(1j * (eta + 2 * phi))

    branches: dict[int, complex] = {0: 1.0 + 0.0j}
    dropped = 0.0
    for u, v, tt in zip(iu, iv, t):
        c, s = np.cos(tt / 4), 1j * np.sin(tt / 4)
        flip = (1 << int(u)) | (1 << int(v))
        new: dict[int, complex] = {}
        for key, val in branches.items():
            a = val * c
            if abs(a) > eps:
                new[key] = new.get(key, 0.0) + a
            else:
                dropped += abs(a)
            b = val * s
            if abs(b) > eps:
                k2 = key ^ flip
                new[k2] = new.get(k2, 0.0) + b
            else:
                dropped += abs(b)
        branches = new

    keys = list(branches)
    coeffs = np.array([branches[k] for k in keys], dtype=complex)
    order = np.argsort(-np.abs(coeffs))
    if max_branches is not None and len(order) > max_branches:
        dropped += float(np.abs(coeffs[order[max_branches:]]).sum())
        order = order[:max_branches]
    keys = [keys[i] for i in order]
    coeffs = coeffs[order]
    masks = np.array([[(k >> b) & 1 for b in range(m)] for k in keys], dtype=bool).reshape(
        len(keys), m
    )
    return JastrowBranches(scalar, diag, masks, coeffs, dropped, len(t))


# --------------------------------------------------------------------------------------
# Sum of Slater determinants
# --------------------------------------------------------------------------------------


@dataclass
class DetExpansion:
    """|chi> = sum_i coeffs[i] |orbs_a[i], orbs_b[i]> with orthonormal orbital columns."""

    coeffs: np.ndarray
    orbs_a: np.ndarray  # (M, norb, n_alpha)
    orbs_b: np.ndarray  # (M, norb, n_beta)

    @classmethod
    def hartree_fock(cls, norb: int, nelec: tuple[int, int]) -> DetExpansion:
        """Build the Hartree-Fock determinant for the given electron counts."""
        na, nb = nelec
        eye = np.eye(norb, dtype=complex)
        return cls(np.ones(1, complex), eye[None, :, :na].copy(), eye[None, :, :nb].copy())

    def __len__(self) -> int:
        return len(self.coeffs)

    def rotate(self, u: np.ndarray) -> DetExpansion:
        """Return a copy with each orbital matrix multiplied by ``u``."""
        return DetExpansion(
            self.coeffs.copy(),
            np.einsum("pq,mqi->mpi", u, self.orbs_a),
            np.einsum("pq,mqi->mpi", u, self.orbs_b),
        )

    def overlap_matrix(self) -> np.ndarray:
        """S_ab = <a|b> (without coefficients)."""
        sa = np.einsum("api,bpj->abij", self.orbs_a.conj(), self.orbs_a)
        sb = np.einsum("api,bpj->abij", self.orbs_b.conj(), self.orbs_b)
        overlaps: np.ndarray = np.linalg.det(sa) * np.linalg.det(sb)
        return overlaps

    def norm2(self) -> float:
        """Return the squared norm of the determinant expansion."""
        s = self.overlap_matrix()
        return float(np.real(self.coeffs.conj() @ s @ self.coeffs))


@dataclass
class LayerStats:
    """Branch counts and discarded coefficient magnitude for one layer."""

    layer: int
    n_in: int
    n_branches: int
    branch_l1: float
    candidates: int
    n_out: int
    dropped_l1: float


def _apply_jastrow_branches(
    state: DetExpansion,
    br: JastrowBranches,
    norb: int,
    eps: float,
    max_dets: int | None,
) -> tuple[DetExpansion, int, float]:
    """Apply exp(i J) as branches to every determinant.

    Keep coefficients with magnitude above ``eps`` and at most ``max_dets``
    of the largest determinants.
    """
    c_new = state.coeffs[:, None] * (br.scalar * br.coeffs)[None, :]  # (M, B)
    mag = np.abs(c_new)
    sel = np.argwhere(mag > eps)
    dropped = float(mag.sum() - mag[sel[:, 0], sel[:, 1]].sum())
    if max_dets is not None and len(sel) > max_dets:
        order = np.argsort(-mag[sel[:, 0], sel[:, 1]])
        dropped += float(mag[sel[order[max_dets:], 0], sel[order[max_dets:], 1]].sum())
        sel = sel[order[:max_dets]]
    i_det, i_br = sel[:, 0], sel[:, 1]
    sign = np.where(br.masks[i_br], -1.0, 1.0)  # (K, 2norb)
    d = br.diag[None, :] * sign
    oa = d[:, :norb, None] * state.orbs_a[i_det]
    ob = d[:, norb:, None] * state.orbs_b[i_det]
    return DetExpansion(c_new[i_det, i_br], oa, ob), int(mag.size), dropped


def propagate_layers(
    circuit: UCJCircuit,
    eps: float = 0.0,
    max_dets: int | None = None,
    branch_eps: float | None = None,
    max_branches: int | None = None,
) -> tuple[DetExpansion, list[LayerStats]]:
    """Propagate the Hartree-Fock determinant through layers 1..L-1 (all but the last).

    Drop determinants with coefficient magnitude at most `eps` after each Jastrow
    layer. Keep at most `max_dets` determinants with the largest magnitudes.
    `branch_eps` and `max_branches` truncate each layer's branch list.
    The default of `branch_eps` is `eps`.
    """
    state = DetExpansion.hartree_fock(circuit.norb, circuit.nelec)
    stats: list[LayerStats] = []
    for k, layer in enumerate(circuit.layers[:-1]):
        u = layer.orbital_rotation
        state = state.rotate(u.conj().T)
        br = jastrow_branches(
            layer.jastrow, eps=eps if branch_eps is None else branch_eps, max_branches=max_branches
        )
        n_in = len(state)
        state, cand, dropped = _apply_jastrow_branches(state, br, circuit.norb, eps, max_dets)
        state = state.rotate(u)
        stats.append(
            LayerStats(
                k + 1, n_in, len(br.coeffs), br.l1, cand, len(state), dropped + br.dropped_l1
            )
        )
    return state, stats


# --------------------------------------------------------------------------------------
# Exact last layer (Heisenberg picture) and Lowdin matrix elements
# --------------------------------------------------------------------------------------


def _dress(
    eta: np.ndarray, theta: np.ndarray, ops: list[tuple[bool, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    """Conjugate a ladder-operator string by exp(i J).

    The result is ``exp(-iJ) X exp(iJ) = exp(i a0) X exp(i a.n)``.

    Uses exp(-iJ) a^dag_u exp(iJ) = exp(-i L_u) a^dag_u and exp(-iJ) a_u exp(iJ) = a_u exp(i L_u),
    L_u = eta_u + sum_v theta_uv n_v, and moves every diagonal factor to the right with
    f(n) a^dag_u = a^dag_u f(n + e_u), f(n) a_u = a_u f(n - e_u).
    """
    t = len(ops[0][1])
    a0 = np.zeros(t)
    pend = np.zeros((t, theta.shape[0]))
    rows = np.arange(t)
    for is_create, idx in ops:
        if is_create:
            a0 -= eta[idx]
            pend -= theta[idx]
            a0 += pend[rows, idx]
        else:
            a0 -= pend[rows, idx]
            a0 += eta[idx]
            pend += theta[idx]
    return a0, pend


class FinalLayerEvaluator:
    """Matrix elements <A| U_L^dag H U_L |B> for the exact last layer U_L = F u_L exp(iJ_L) u_L^dag.

    h1 contains `(norb, norb)` one-body integrals. eri contains `(norb,)*4`
    chemist-notation two-body integrals.
    H = sum h_pq a^dag_{p s} a_{q s} + 1/2 sum (pq|rs) a^dag_{p s} a^dag_{r t} a_{s t} a_{q s} + ecore.
    """

    def __init__(
        self,
        circuit: UCJCircuit,
        h1: ArrayLike,
        eri: ArrayLike,
        ecore: float = 0.0,
        tol: float = 1e-14,
    ) -> None:
        """Prepare one-body and two-body matrix terms for the circuit's final layer."""
        n = circuit.norb
        self.norb, self.nelec, self.ecore = n, circuit.nelec, float(ecore)
        last = circuit.layers[-1]
        self.u_last = last.orbital_rotation
        w = (
            self.u_last
            if circuit.final_orbital_rotation is None
            else circuit.final_orbital_rotation @ self.u_last
        )
        h1r = w.conj().T @ np.asarray(h1) @ w
        g = np.asarray(eri, dtype=complex)
        g = np.einsum("pa,pqrs->aqrs", w.conj(), g, optimize=True)
        g = np.einsum("qb,aqrs->abrs", w, g, optimize=True)
        g = np.einsum("rc,abrs->abcs", w.conj(), g, optimize=True)
        g = np.einsum("sd,abcs->abcd", w, g, optimize=True)
        eta, theta = last.eta_theta()

        # One-body terms use creation and annihilation indices with the same spin.
        p, q = np.nonzero(np.abs(h1r) > tol)
        cs, P1, Q1 = [], [], []
        for s in (0, 1):
            cs.append(h1r[p, q])
            P1.append(p + s * n)
            Q1.append(q + s * n)
        self.c1 = np.concatenate(cs)
        self.P1, self.Q1 = np.concatenate(P1), np.concatenate(Q1)
        a0, a = _dress(eta, theta, [(True, self.P1), (False, self.Q1)])
        self.c1 = self.c1 * np.exp(1j * a0)
        self.a1 = a

        # Two-body terms use one half times (pq|rs) for a^dag_P a^dag_R a_S a_Q.
        # P and Q have spin s. R and S have spin t.
        p, q, r, s_ = np.nonzero(np.abs(g) > tol)
        coef = 0.5 * g[p, q, r, s_]
        C, P, Q, R, S = [], [], [], [], []
        for sa in (0, 1):
            for sb in (0, 1):
                Pi, Qi, Ri, Si = p + sa * n, q + sa * n, r + sb * n, s_ + sb * n
                ok = (Pi != Ri) & (Qi != Si)
                C.append(coef[ok])
                P.append(Pi[ok])
                Q.append(Qi[ok])
                R.append(Ri[ok])
                S.append(Si[ok])
        self.c2 = np.concatenate(C)
        self.P2, self.Q2, self.R2, self.S2 = (np.concatenate(x) for x in (P, Q, R, S))
        a0, a = _dress(
            eta, theta, [(True, self.P2), (True, self.R2), (False, self.S2), (False, self.Q2)]
        )
        self.c2 = self.c2 * np.exp(1j * a0)
        self.a2 = a
        self.n_terms = len(self.c1) + len(self.c2)

    def prepare(self, state: DetExpansion) -> DetExpansion:
        """Move determinants into the last Jastrow frame using ``|B'> = u_L^dag |B>``."""
        return state.rotate(self.u_last.conj().T)

    def _blocks(self, Aa, Ab, Ba, Bb, a):
        """Per-term phase-dressed ket orbitals and overlap matrices for each spin."""
        n = self.norb
        Ba2 = np.exp(1j * a[:, :n])[:, :, None] * Ba[None]  # (T, n, na)
        Bb2 = np.exp(1j * a[:, n:])[:, :, None] * Bb[None]
        Sa = np.einsum("pi,tpj->tij", Aa.conj(), Ba2)
        Sb = np.einsum("pi,tpj->tij", Ab.conj(), Bb2)
        return (Aa, Ab), (Ba2, Bb2), (Sa, Sb)

    @staticmethod
    def _upd(S, A, B2, t, p, q):
        """Update the overlap for Gaussian ``I + E_pq`` using its rank-one form."""
        return np.einsum("ti,tj->tij", A[p].conj(), B2[t, q])

    def pair(
        self, Aa: np.ndarray, Ab: np.ndarray, Ba: np.ndarray, Bb: np.ndarray
    ) -> tuple[complex, complex, float]:
        """Return (<A|H'|B>, <A|B>, min |det S| over terms) for determinants in the last-layer frame.

        Matrix elements use Gaussian determinant differences, with no matrix inverse.
          1 + a^dag_p a_q = Gamma(I + E_pq), so <a^dag_p a_q> = f(I + E_pq) - f(I),
          a^dag_p a^dag_r a_s a_q = X Y - delta_qr a^dag_p a_s with X = a^dag_p a_q, Y = a^dag_r a_s,
          <X Y> = f((I+E_pq)(I+E_rs)) - f(I+E_pq) - f(I+E_rs) + f(I),
        where f(M) = <A| Gamma(M) |B> is a product of per-spin determinants. This is exact
        also when the overlap matrix is singular.
        """
        n = self.norb
        s0 = np.linalg.det(Aa.conj().T @ Ba) * np.linalg.det(Ab.conj().T @ Bb)
        A = (Aa, Ab)

        # one-body
        a = self.a1
        _, B2, S = self._blocks(Aa, Ab, Ba, Bb, a)
        T = np.arange(len(a))
        sp = (self.P1 >= n).astype(int)
        p, q = self.P1 % n, self.Q1 % n
        dS = [np.linalg.det(S[0]), np.linalg.det(S[1])]
        f_i = dS[0] * dS[1]
        val = np.empty(len(a), complex)
        for sg in (0, 1):
            m = sp == sg
            Sm = S[sg][m] + self._upd(None, A[sg], B2[sg], T[m], p[m], q[m])
            val[m] = np.linalg.det(Sm) * dS[1 - sg][m] - f_i[m]
        e1 = np.sum(self.c1 * val)
        dmin = float(np.min(np.abs(f_i), initial=np.inf))

        # These two-body terms use a^dag_P a^dag_R a_S a_Q.
        # P and Q have spin s1. R and S have spin s2.
        a = self.a2
        _, B2, S = self._blocks(Aa, Ab, Ba, Bb, a)
        T = np.arange(len(a))
        s1, s2 = (self.P2 >= n).astype(int), (self.R2 >= n).astype(int)
        p, q, r, s_ = self.P2 % n, self.Q2 % n, self.R2 % n, self.S2 % n
        dS = [np.linalg.det(S[0]), np.linalg.det(S[1])]
        f_i = dS[0] * dS[1]
        val = np.empty(len(a), complex)
        for sg in (0, 1):
            # Same-spin terms use block sg. The other block contributes a determinant.
            m = (s1 == sg) & (s2 == sg)
            if m.any():
                t, pm, qm, rm, sm = T[m], p[m], q[m], r[m], s_[m]
                Sb_, Ab_, B2b = S[sg][m], A[sg], B2[sg]
                ux = self._upd(None, Ab_, B2b, t, pm, qm)
                uy = self._upd(None, Ab_, B2b, t, rm, sm)
                ups = self._upd(None, Ab_, B2b, t, pm, sm)
                dqr = (qm == rm).astype(float)[:, None, None]
                other = dS[1 - sg][m]
                f_x = np.linalg.det(Sb_ + ux) * other
                f_y = np.linalg.det(Sb_ + uy) * other
                f_xy = np.linalg.det(Sb_ + ux + uy + dqr * ups) * other
                f_ps = np.linalg.det(Sb_ + ups) * other
                fi = f_i[m]
                val[m] = f_xy - f_x - f_y + fi - dqr[:, 0, 0] * (f_ps - fi)
        for sg in (0, 1):
            # Opposite-spin terms use separate blocks. delta_QR equals zero.
            m = (s1 == sg) & (s2 == 1 - sg)
            if m.any():
                t = T[m]
                dx = np.linalg.det(S[sg][m] + self._upd(None, A[sg], B2[sg], t, p[m], q[m]))
                dy = np.linalg.det(
                    S[1 - sg][m] + self._upd(None, A[1 - sg], B2[1 - sg], t, r[m], s_[m])
                )
                ds_, do_ = dS[sg][m], dS[1 - sg][m]
                val[m] = dx * dy - dx * do_ - ds_ * dy + ds_ * do_
        e2 = np.sum(self.c2 * val)
        dmin = min(dmin, float(np.min(np.abs(f_i), initial=np.inf)))
        return e1 + e2 + self.ecore * s0, s0, dmin

    def matrices(
        self, state: DetExpansion, progress: Callable[[int, int], None] | None = None
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Hamiltonian and overlap matrices over the determinants (after the last layer)."""
        st = self.prepare(state)
        m = len(st)
        H = np.zeros((m, m), complex)
        S = np.zeros((m, m), complex)
        dmin = np.inf
        for i in range(m):
            for j in range(i, m):
                h, s, d = self.pair(st.orbs_a[i], st.orbs_b[i], st.orbs_a[j], st.orbs_b[j])
                H[i, j], S[i, j] = h, s
                H[j, i], S[j, i] = np.conj(h), np.conj(s)
                dmin = min(dmin, d)
            if progress is not None:
                progress(i, m)
        return H, S, dmin


def _noci_energy(H: np.ndarray, S: np.ndarray, lin_tol: float = 1e-10) -> float:
    """Lowest eigenvalue of H c = E S c after canonical orthogonalisation."""
    w, v = np.linalg.eigh(0.5 * (S + S.conj().T))
    keep = w > lin_tol * w.max()
    x = v[:, keep] / np.sqrt(w[keep])
    hh = x.conj().T @ H @ x
    return float(np.linalg.eigvalsh(0.5 * (hh + hh.conj().T))[0])


@dataclass
class GBPResult:
    """Energies, state norm, and approximation diagnostics of a GBP run."""

    energy: float
    noci_energy: float
    norm2: float
    n_dets: int
    layer_stats: list[LayerStats] = field(default_factory=list)
    min_abs_det: float = np.nan
    """Smallest term-overlap determinant magnitude, or infinity if none was evaluated."""


def gbp_energy(
    circuit: UCJCircuit,
    h1: ArrayLike,
    eri: ArrayLike,
    ecore: float = 0.0,
    eps: float = 0.0,
    max_dets: int | None = None,
    branch_eps: float | None = None,
    max_branches: int | None = None,
) -> GBPResult:
    """Return the Rayleigh quotient and NOCI energy of the truncated UCJ state.

    Raises:
        ValueError: If truncation leaves a state with zero or nonfinite norm.
    """
    state, stats = propagate_layers(circuit, eps, max_dets, branch_eps, max_branches)
    ev = FinalLayerEvaluator(circuit, h1, eri, ecore)
    H, S, dmin = ev.matrices(state)
    c = state.coeffs
    norm2 = float(np.real(c.conj() @ S @ c))
    if not np.isfinite(norm2) or norm2 <= 0:
        raise ValueError("the truncated state must have a positive finite norm")
    e = float(np.real(c.conj() @ H @ c) / norm2)
    return GBPResult(e, _noci_energy(H, S), norm2, len(state), stats, dmin)


# --------------------------------------------------------------------------------------
# Branch every layer without an exact final layer.
# --------------------------------------------------------------------------------------


def propagate_all_layers(
    circuit: UCJCircuit,
    eps: float = 0.0,
    max_dets: int | None = None,
    branch_eps: float | None = None,
    max_branches: int | None = None,
) -> tuple[DetExpansion, list[LayerStats]]:
    """Branch every Jastrow layer, including the last, and apply the final orbital rotation.

    The result is the truncated UCJ state itself as a plain sum of Slater determinants.
    """
    state = DetExpansion.hartree_fock(circuit.norb, circuit.nelec)
    stats: list[LayerStats] = []
    for k, layer in enumerate(circuit.layers):
        u = layer.orbital_rotation
        state = state.rotate(u.conj().T)
        br = jastrow_branches(
            layer.jastrow, eps=eps if branch_eps is None else branch_eps, max_branches=max_branches
        )
        n_in = len(state)
        state, cand, dropped = _apply_jastrow_branches(state, br, circuit.norb, eps, max_dets)
        state = state.rotate(u)
        stats.append(
            LayerStats(
                k + 1, n_in, len(br.coeffs), br.l1, cand, len(state), dropped + br.dropped_l1
            )
        )
    if circuit.final_orbital_rotation is not None:
        state = state.rotate(circuit.final_orbital_rotation)
    return state, stats


class DeterminantPairEvaluator:
    """<A|H|B> for plain Slater determinants (non-orthogonal Wick, one overlap per pair).

    Uses the transition density with an SVD of the per-spin overlap, so it is exact also when
    the overlap is singular (generalized Wick theorem for zero overlaps, Burton 2021) for
    nullity <= 2 in total, which covers one- and two-body operators.
    """

    def __init__(self, norb: int, h1: ArrayLike, eri: ArrayLike, ecore: float = 0.0) -> None:
        self.norb = norb
        self.h1 = np.asarray(h1, dtype=complex)
        self.eri = np.asarray(eri, dtype=complex)
        self.ecore = float(ecore)

    @staticmethod
    def _spin_parts(A, B, tol=1e-10):
        """Return ``(det S, rho, [W_k])`` for one spin.

        Here ``S = A^dag B = U diag(s) V^dag``.

        rho_qp = <a^dag_p a_q> / <A|B> when nonsingular. With zero singular values we return the
        co-density pieces needed by the generalised Wick theorem. For each zero singular
        value k, W_k = B v_k (u_k^dag A^dag) (rank one), and the reduced overlap det.
        """
        S = A.conj().T @ B
        if S.size == 0:
            return 1.0 + 0j, np.zeros((A.shape[0], A.shape[0]), complex), [], 1.0 + 0j
        U, s, Vh = np.linalg.svd(S)
        phase = np.linalg.det(U) * np.linalg.det(Vh)
        zero = s < tol * max(1.0, s.max())
        s_nz = np.where(zero, 1.0, s)
        red = phase * np.prod(s_nz)  # product of non-zero singular values times phase
        Bv = B @ Vh.conj().T  # (n, ne)
        Au = A @ U  # (n, ne)
        # Build M from nonzero singular modes. rho_xy is the matrix entry M[x, y].
        inv = np.where(zero, 0.0, 1.0 / s_nz)
        M = (Bv * inv[None, :]) @ Au.conj().T
        W = [np.outer(Bv[:, k], Au[:, k].conj()) for k in np.nonzero(zero)[0]]
        full = red if not zero.any() else 0.0 + 0j
        return full, M, W, red

    def pair(
        self, Aa: np.ndarray, Ab: np.ndarray, Ba: np.ndarray, Bb: np.ndarray
    ) -> tuple[complex, complex]:
        h1, g = self.h1, self.eri
        pa = self._spin_parts(Aa, Ba)
        pb = self._spin_parts(Ab, Bb)
        nz = len(pa[2]) + len(pb[2])
        s0 = pa[0] * pb[0]
        if nz > 2:
            return 0.0 + 0j, s0
        red = pa[3] * pb[3]
        Ma, Mb = pa[1], pb[1]

        def one(P):  # sum_pq h_pq P[q, p]
            return np.einsum("pq,qp->", h1, P)

        def coulomb(P, Q):  # 1/2 sum (pq|rs) P[q,p] Q[s,r]
            return 0.5 * np.einsum("pqrs,qp,sr->", g, P, Q, optimize=True)

        def exch(P, Q):  # 1/2 sum (pq|rs) P[s,p] Q[q,r]
            return 0.5 * np.einsum("pqrs,sp,qr->", g, P, Q, optimize=True)

        if nz == 0:
            e1 = one(Ma) + one(Mb)
            e2 = coulomb(Ma + Mb, Ma + Mb) - exch(Ma, Ma) - exch(Mb, Mb)
            return red * (e1 + e2) + self.ecore * s0, s0
        # The generalized Wick expansion handles zero overlaps.
        # Contract each zero mode exactly once.
        Ws = [(0, w) for w in pa[2]] + [(1, w) for w in pb[2]]
        if nz == 1:
            sp, W = Ws[0]
            M_same = Ma if sp == 0 else Mb
            M_other = Mb if sp == 0 else Ma
            e1 = one(W)
            e2 = (
                coulomb(W, M_same + M_other)
                + coulomb(M_same + M_other, W)
                - exch(W, M_same)
                - exch(M_same, W)
            )
            return red * (e1 + e2), s0
        (s1, W1), (s2, W2) = Ws
        e2 = coulomb(W1, W2) + coulomb(W2, W1)
        if s1 == s2:
            e2 -= exch(W1, W2) + exch(W2, W1)
        return red * e2, s0

    def matrices(self, state: DetExpansion) -> tuple[np.ndarray, np.ndarray]:
        """Return Hamiltonian and overlap matrices for the determinant expansion."""
        m = len(state)
        H = np.zeros((m, m), complex)
        S = np.zeros((m, m), complex)
        for i in range(m):
            for j in range(i, m):
                h, s = self.pair(state.orbs_a[i], state.orbs_b[i], state.orbs_a[j], state.orbs_b[j])
                H[i, j], S[i, j] = h, s
                H[j, i], S[j, i] = np.conj(h), np.conj(s)
        return H, S
