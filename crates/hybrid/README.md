## propaq-hybrid 

This crate implements hybrid Schrodinger-Heisenberg propagation. It computes the overlap of a quantum state $|\Psi\rangle$ with a Heisenberg-propagated observable $\sum_i c_i P_i$ as
$\mathbb{E}[\mathcal{O}] = \sum_i c_i \langle\Psi|P_i|\Psi\rangle$. This crate is an internal dependency of `propaq`. Use the Python interface to access this feature.
