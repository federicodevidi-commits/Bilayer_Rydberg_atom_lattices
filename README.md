# Bilayer Rydberg Atom Lattices

Numerical investigation of quantum phases and phase transitions in bilayer Rydberg-atom systems using tensor-network methods.

## Overview

This project investigates the ground-state properties of interacting Rydberg atoms arranged in two parallel square lattices. The system consists of two coupled layers, with tunable interlayer separation and van der Waals interactions.

The main objective is to explore how the interplay between intra-layer and inter-layer interactions gives rise to different quantum phases and phase transitions.

The project was developed as part of my Master's thesis in Physics at the University of Padova.

## Physical model

Each lattice site hosts a two-level atom, with the ground state and Rydberg-excited state represented by a spin-1/2 degree of freedom.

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
- \(V_{ij}\) describes the van der Waals interactions.

For the bilayer geometry, the interaction depends on whether atoms belong to the same or different layers.

## Numerical methods

The ground states are investigated using tree tensor network (TTN) methods.

Each rung, consisting of two vertically aligned atoms, is treated as a four-dimensional local Hilbert space. This allows the two-layer structure to be incorporated directly into the tensor-network representation.

The simulations employ:

- Tree tensor network states;
- Variational ground-state optimisation;
- Finite-size scaling and analysis of phase transitions;
- Correlation functions and order parameters;
- Binder cumulants and structure factors.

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
