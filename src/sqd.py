"""
sqd.py — Sampled Quantum Diagonalization + Krylov Augmentation

Implements:
  sqd_solve(H, psi_ref, n_configs, noise, n_iter)
      Classical simulation of SQD: samples configurations from a reference
      state, projects the Hamiltonian onto the sampled subspace, and
      iteratively refines via self-consistent diagonalisation.

  krylov_augment(H, v0, n_krylov)
      Lanczos-Krylov augmentation: takes the SQD ground state as seed,
      builds a Krylov subspace via successive H applications, and
      diagonalises the projected tridiagonal system.

  sqd_krylov(H, psi_ref, n_configs, noise, n_iter, n_krylov)
      Full pipeline: SQD → Krylov → returns refined energy + state.

Reference:
  Robledo-Moreno et al., Science Advances 2025 (SQD)
  Liepuoniute et al., JCTC 2025 (Krylov extension)
"""

import numpy as np
from scipy.linalg import eigh


# ─── SQD Core ─────────────────────────────────────────────────────────────────

def sample_configs(psi, n_configs, noise=0.0, rng=None):
    """
    Simulate quantum circuit sampling by drawing determinant indices
    from |psi|² with optional depolarising noise.

    Parameters
    ----------
    psi      : 1-D array, FCI-like reference state (unnormalised OK)
    n_configs: number of unique configurations to retain
    noise    : fraction (0–1) of probability redistributed uniformly
               (models quantum hardware noise)
    rng      : numpy random Generator (for reproducibility)

    Returns
    -------
    config_indices : sorted array of unique determinant indices
    """
    if rng is None:
        rng = np.random.default_rng(42)

    probs = psi**2
    probs /= probs.sum()

    if noise > 0:
        uniform = np.ones(len(probs)) / len(probs)
        probs = (1 - noise) * probs + noise * uniform

    # Draw n_shots >> n_configs to get n_configs unique indices
    n_shots = max(n_configs * 20, 10_000)
    shots = rng.choice(len(probs), size=n_shots, p=probs, replace=True)
    unique = np.unique(shots)

    # If too many, keep the most probable; if too few, pad with top-prob configs
    if len(unique) >= n_configs:
        # Rank by empirical frequency
        freq = np.bincount(shots, minlength=len(probs))
        top  = np.argsort(freq)[::-1][:n_configs]
        return np.sort(top)
    else:
        # Not enough: supplement with highest-probability configs
        top = np.argsort(probs)[::-1][:n_configs]
        return np.sort(np.unique(np.concatenate([unique, top]))[:n_configs])


def project_hamiltonian(H_full, config_indices):
    """
    Extract the sub-block of H_full indexed by config_indices.
    H_sub[i,j] = H_full[config_indices[i], config_indices[j]]
    """
    idx = np.ix_(config_indices, config_indices)
    return H_full[idx]


def sqd_solve(H_full, psi_ref, n_configs, noise=0.0, n_iter=5,
              n_batches=4, rng=None, verbose=False):
    """
    Sampled Quantum Diagonalization.

    Algorithm (Robledo-Moreno 2025):
      1. Sample n_configs configurations from |psi_ref|²  (per batch)
      2. Project H onto sampled subspace, diagonalise → psi_SQD
      3. Use psi_SQD to resample (self-consistent loop for n_iter steps)
      4. Return lowest energy over all iterations/batches

    Parameters
    ----------
    H_full    : (dim, dim) full CI Hamiltonian
    psi_ref   : (dim,) reference state (LUCJ ansatz or Hartree-Fock)
    n_configs : number of configurations to sample
    noise     : hardware noise fraction (0 = ideal)
    n_iter    : number of self-consistent SQD iterations
    n_batches : number of independent sample batches (averaged)
    rng       : numpy RNG

    Returns
    -------
    E_sqd      : best ground-state energy found
    psi_sqd    : corresponding ground-state vector (full dim)
    history    : energy at each iteration (for convergence plots)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    dim = H_full.shape[0]
    best_energy = np.inf
    best_psi    = np.zeros(dim)
    history     = []

    psi_current = psi_ref.copy()
    psi_current /= np.linalg.norm(psi_current)

    for it in range(n_iter):
        batch_energies = []
        batch_psis     = []

        for b in range(n_batches):
            # Sample configurations
            configs = sample_configs(psi_current, n_configs, noise, rng)

            # Project and diagonalise
            H_sub = project_hamiltonian(H_full, configs)
            try:
                evals, evecs = eigh(H_sub)
            except np.linalg.LinAlgError:
                continue

            e0  = evals[0]
            v0  = evecs[:, 0]

            # Embed back into full space
            psi_full = np.zeros(dim)
            psi_full[configs] = v0

            batch_energies.append(e0)
            batch_psis.append(psi_full)

        if not batch_energies:
            continue

        # Take batch with lowest energy
        best_batch = np.argmin(batch_energies)
        iter_energy = batch_energies[best_batch]
        iter_psi    = batch_psis[best_batch]

        history.append(iter_energy)
        if verbose:
            print(f"  SQD iter {it+1}/{n_iter}: E = {iter_energy:.8f} Eh")

        if iter_energy < best_energy:
            best_energy = iter_energy
            best_psi    = iter_psi

        # Update reference state for next iteration
        psi_current = best_psi.copy()
        psi_current /= max(np.linalg.norm(psi_current), 1e-12)

    return best_energy, best_psi, history


# ─── Krylov Augmentation ──────────────────────────────────────────────────────

def krylov_augment(H_full, v0, n_krylov=10, verbose=False):
    """
    Lanczos-Krylov augmentation (Liepuoniute 2025).

    Starting from initial vector v0 (e.g. SQD ground state), builds a
    Krylov subspace K_m = span{v0, Hv0, H²v0, ..., H^{m-1} v0} via
    the Lanczos recursion, then diagonalises the resulting tridiagonal
    matrix to refine the ground-state energy.

    This is mathematically equivalent to a small-scale Davidson / Lanczos
    diagonalisation seeded with the quantum-computed state — systematically
    incorporating configurations outside the original SQD subspace.

    Parameters
    ----------
    H_full   : (dim, dim) full CI Hamiltonian
    v0       : (dim,) seed vector (SQD ground state, normalised)
    n_krylov : number of Lanczos steps (subspace dimension)

    Returns
    -------
    E_krylov : refined ground-state energy
    psi_kry  : corresponding state vector (dim,)
    alphas   : Lanczos diagonal elements
    betas    : Lanczos off-diagonal elements
    """
    dim = len(v0)
    n_krylov = min(n_krylov, dim)

    # Lanczos vectors (orthonormal)
    V = np.zeros((dim, n_krylov))
    alphas = np.zeros(n_krylov)
    betas  = np.zeros(n_krylov - 1)

    V[:, 0] = v0 / np.linalg.norm(v0)

    w = H_full @ V[:, 0]
    alphas[0] = V[:, 0] @ w
    r = w - alphas[0] * V[:, 0]

    for j in range(1, n_krylov):
        beta = np.linalg.norm(r)
        if beta < 1e-12:
            # Invariant subspace reached
            n_krylov = j
            alphas = alphas[:j]
            betas  = betas[:j-1]
            V = V[:, :j]
            if verbose:
                print(f"  Krylov: invariant subspace at step {j}, β={beta:.2e}")
            break

        betas[j-1] = beta
        V[:, j] = r / beta

        # Full reorthogonalisation (Gram-Schmidt) to avoid numerical drift
        for k in range(j):
            V[:, j] -= (V[:, k] @ V[:, j]) * V[:, k]
        V[:, j] /= max(np.linalg.norm(V[:, j]), 1e-14)

        w = H_full @ V[:, j]
        alphas[j] = V[:, j] @ w
        r = w - alphas[j] * V[:, j] - betas[j-1] * V[:, j-1]

        if verbose and j % 5 == 0:
            print(f"  Krylov step {j}: α={alphas[j]:.6f}, β={betas[j-1]:.2e}")

    # Build tridiagonal matrix and diagonalise
    m = len(alphas)
    T = np.diag(alphas) + np.diag(betas, -1) + np.diag(betas, 1)
    evals_T, evecs_T = eigh(T)

    E_krylov = evals_T[0]
    # Reconstruct full-space state from Krylov basis
    psi_kry = V[:, :m] @ evecs_T[:, 0]

    if verbose:
        print(f"  Krylov energy: {E_krylov:.8f} Eh  (subspace dim={m})")

    return E_krylov, psi_kry, alphas, betas


# ─── Full SQD+Krylov Pipeline ─────────────────────────────────────────────────

def sqd_krylov(H_full, psi_ref, n_configs, noise=0.0,
               n_iter=5, n_krylov=10, rng=None, verbose=False):
    """
    Full SQD → Krylov pipeline.

    Returns dict with energies from each stage and convergence histories.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Stage 1: SQD
    E_sqd, psi_sqd, sqd_hist = sqd_solve(
        H_full, psi_ref, n_configs, noise=noise,
        n_iter=n_iter, rng=rng, verbose=verbose)

    # Stage 2: Krylov augmentation seeded from SQD state
    E_kry, psi_kry, alphas, betas = krylov_augment(
        H_full, psi_sqd, n_krylov=n_krylov, verbose=verbose)

    return {
        'E_sqd':      E_sqd,
        'E_krylov':   E_kry,
        'psi_sqd':    psi_sqd,
        'psi_krylov': psi_kry,
        'sqd_history': sqd_hist,
        'n_configs':  n_configs,
        'krylov_dim': len(alphas),
    }
