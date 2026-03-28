"""
fock.py — Fock space basis and Hamiltonian matrix

Slater-Condon rules with chemist ERI (ij|kl), separating spin correctly.

Convention:
  h1e[i,j]      = <i|T+V|j>  (spatial MO integrals)
  eri[i,j,k,l]  = (ij|kl) chemist = int phi_i*(1) phi_j(1) (1/r12) phi_k*(2) phi_l(2)
"""

import numpy as np
from itertools import combinations

def occ_to_mask(occs):
    m = 0
    for o in occs: m |= (1 << o)
    return m

def mask_to_occ(mask, max_orbs=30):
    return [i for i in range(max_orbs) if (mask >> i) & 1]

def popcount(x): return bin(x).count('1')

def parity_sign(mask, p):
    return (-1) ** popcount(mask & ((1 << p) - 1))

def generate_basis(n_orbs, n_alpha, n_beta):
    alpha_strings = [occ_to_mask(c) for c in combinations(range(n_orbs), n_alpha)]
    beta_strings  = [occ_to_mask(c) for c in combinations(range(n_orbs), n_beta)]
    basis = [(a, b) for a in alpha_strings for b in beta_strings]
    return basis, alpha_strings, beta_strings

def slater_condon(det_I, det_J, h1e, eri):
    n = h1e.shape[0]
    aI, bI = det_I; aJ, bJ = det_J
    a_diff = aI ^ aJ; b_diff = bI ^ bJ
    a_ann = a_diff & aI; a_cre = a_diff & aJ
    b_ann = b_diff & bI; b_cre = b_diff & bJ
    na = popcount(a_ann); nb = popcount(b_ann); nd = na+nb

    if nd == 0:
        occ_a = mask_to_occ(aI, n); occ_b = mask_to_occ(bI, n)
        val = sum(h1e[i,i] for i in occ_a) + sum(h1e[i,i] for i in occ_b)
        for idx,p in enumerate(occ_a):
            for q in occ_a[idx+1:]: val += eri[p,p,q,q] - eri[p,q,q,p]
        for idx,p in enumerate(occ_b):
            for q in occ_b[idx+1:]: val += eri[p,p,q,q] - eri[p,q,q,p]
        for p in occ_a:
            for q in occ_b: val += eri[p,p,q,q]
        return val

    if nd == 1:
        if na == 1:
            p = mask_to_occ(a_ann,n)[0]; q = mask_to_occ(a_cre,n)[0]
            com = mask_to_occ(aI & aJ, n); opp = mask_to_occ(bI, n)
            sgn = parity_sign(aI,p)*parity_sign(aJ,q)
        else:
            p = mask_to_occ(b_ann,n)[0]; q = mask_to_occ(b_cre,n)[0]
            com = mask_to_occ(bI & bJ, n); opp = mask_to_occ(aI, n)
            sgn = parity_sign(bI,p)*parity_sign(bJ,q)
        val = h1e[p,q]
        for r in com: val += eri[p,q,r,r] - eri[p,r,r,q]
        for r in opp: val += eri[p,q,r,r]
        return sgn*val

    if nd == 2:
        if na == 2:
            ps = sorted(mask_to_occ(a_ann,n)); qs = sorted(mask_to_occ(a_cre,n))
            p,p2=ps; q,q2=qs
            sgn = (parity_sign(aI,p)*parity_sign(aI^(1<<p),p2)*
                   parity_sign(aJ,q)*parity_sign(aJ^(1<<q),q2))
            return sgn*(eri[p,q,p2,q2]-eri[p,q2,p2,q])
        elif na == 0:
            ps = sorted(mask_to_occ(b_ann,n)); qs = sorted(mask_to_occ(b_cre,n))
            p,p2=ps; q,q2=qs
            sgn = (parity_sign(bI,p)*parity_sign(bI^(1<<p),p2)*
                   parity_sign(bJ,q)*parity_sign(bJ^(1<<q),q2))
            return sgn*(eri[p,q,p2,q2]-eri[p,q2,p2,q])
        else:
            p=mask_to_occ(a_ann,n)[0]; q=mask_to_occ(a_cre,n)[0]
            r=mask_to_occ(b_ann,n)[0]; s=mask_to_occ(b_cre,n)[0]
            return (parity_sign(aI,p)*parity_sign(aJ,q)*
                    parity_sign(bI,r)*parity_sign(bJ,s)*eri[p,q,r,s])
    return 0.0

def build_hamiltonian(basis, h1e, eri, e_nuc=0.0, verbose=False):
    dim = len(basis)
    H = np.zeros((dim,dim))
    if verbose: print(f"  Building {dim}x{dim} CI Hamiltonian...")
    for I in range(dim):
        for J in range(I, dim):
            v = slater_condon(basis[I], basis[J], h1e, eri)
            H[I,J] = v; H[J,I] = v
        H[I,I] += e_nuc
    return H

def make_h2e_antisym(eri):
    return np.einsum('prqs->pqrs', eri) - np.einsum('psqr->pqrs', eri)
