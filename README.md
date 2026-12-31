# Bilayer Rydberg Atom Lattices

This project investigates the ground-state phase diagram of a Bilayer of Rydberg atoms, interacting via density-density van der Waals interactions.

## Physical model

The system is described by the Hamiltonian:

$$
H = \frac{\Omega}{2}\sum_i \sigma_i^x
- \Delta\sum_i n_i
+ \sum_{i<j} V_{ij}n_i n_j
$$
where:

- \(\Omega\) is the Rabi frequency;
- \(\Delta\) is the detuning;
- \(n_i\) is the Rydberg excitation number operator;
- \(V_{ij}\)=(Rb/a)^6 describes the van der Waals interactions.

## Numerical methods

The ground states are investigated using tree tensor network (TTN) methods.

Each rung, consisting of two vertically aligned atoms, is treated as a four-dimensional local Hilbert space. This allows the two-layer structure to be incorporated directly into the tensor-network representation. The system is treated as a two-dimensional lattice with four-dimensional local Hilbert spaces.

The numerical implementation uses the [Quantum Tea](https://github.com/Darkhadrons/qtealeaves) tensor-network software ecosystem.

## Research topics

The project explores several aspects of the bilayer phase diagram:

- **Disordered-to-\(Z_2\) transition:** emergence of checkerboard order.
- **\(Z_2\) and \(Z_2^+\) phases:** effects of interlayer coupling and layer-exchange symmetry.
- **\(Z_2^+\)-to-\(Z_4\) transition:** emergence of additional spatial ordering.
- **Shifted bilayer geometries:** influence of relative lattice displacement on the ordered phases.

## Requirements

- Python
- PyTorch
- Quantum Tea (`qtealeaves` / `qredtea`)

The simulations were developed and tested in a Linux environment, including GPU-accelerated calculations.

## Author

**Federico De Vidi**

MSc Physics, University of Padova

[GitHub profile](https://github.com/federicodevidi-commits)
