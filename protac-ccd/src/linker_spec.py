"""Bond perception and linker-path analysis for PROTAC-like ligands.

Pure geometry on a coordinate set: infer connectivity from covalent radii, find
the acyclic single bonds, cut the molecule into rigid fragments at those bonds,
and walk the fragment tree.  Nothing here is specific to any molecule, and
nothing here chooses anchors -- that is the user's decision (see the make-spec
subcommand of protac_ccd.py).
"""
from __future__ import annotations

import itertools
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Cordero et al. 2008 covalent radii (Angstrom)
COVALENT_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
                  "P": 1.07, "S": 1.05, "CL": 1.02, "BR": 1.20, "I": 1.39,
                  "B": 0.84, "SI": 1.11, "SE": 1.20}

# A bond shorter than this for its element pair is not a plain single bond:
# double, amide, or aromatic/conjugated.  Those are held fixed.
SINGLE_BOND_MIN = {("C", "C"): 1.43, ("C", "N"): 1.38, ("C", "O"): 1.36,
                   ("C", "S"): 1.74, ("N", "N"): 1.38, ("N", "O"): 1.38,
                   ("N", "S"): 1.70, ("O", "P"): 1.55, ("C", "P"): 1.80}


def infer_bonds(coords, elements, tolerance: float = 0.45) -> List[Tuple[int, int]]:
    """Covalent connectivity: bonded when closer than r_i + r_j + tolerance."""
    coords = np.asarray(coords, float)
    bonds = []
    n = len(coords)
    for i in range(n):
        ri = COVALENT_RADII.get(elements[i].upper(), 0.77)
        for j in range(i + 1, n):
            rj = COVALENT_RADII.get(elements[j].upper(), 0.77)
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if 0.4 < d < ri + rj + tolerance:
                bonds.append((i, j))
    return bonds


def bridges(n: int, bonds: Sequence[Tuple[int, int]]) -> set:
    """Acyclic bonds (Tarjan): those whose removal disconnects the graph."""
    adj: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(n)}
    for k, (i, j) in enumerate(bonds):
        adj[i].append((j, k))
        adj[j].append((i, k))
    disc = [0] * n
    low = [0] * n
    visited = [False] * n
    timer = [1]
    out = set()

    def dfs(root):
        stack = [(root, -1, iter(adj[root]))]
        visited[root] = True
        disc[root] = low[root] = timer[0]
        timer[0] += 1
        while stack:
            u, pe, it = stack[-1]
            advanced = False
            for v, e in it:
                if e == pe:
                    continue
                if not visited[v]:
                    visited[v] = True
                    disc[v] = low[v] = timer[0]
                    timer[0] += 1
                    stack.append((v, e, iter(adj[v])))
                    advanced = True
                    break
                low[u] = min(low[u], disc[v])
            if not advanced:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:
                        out.add(pe)

    for s in range(n):
        if not visited[s]:
            dfs(s)
    return {bonds[k] for k in out}


def candidate_torsions(coords, elements, bonds, strict: bool = True):
    """Acyclic single bonds between two non-terminal heavy atoms.

    Returns (free, flagged): ``flagged`` are acyclic bonds that are too short
    for their element pair to be a plain single bond -- amide, double or
    conjugated -- which are held fixed when ``strict`` is true.
    """
    coords = np.asarray(coords, float)
    br = bridges(len(coords), bonds)
    degree = {i: 0 for i in range(len(coords))}
    for i, j in bonds:
        degree[i] += 1
        degree[j] += 1
    free, flagged = [], []
    for (i, j) in bonds:
        if (i, j) not in br or degree[i] < 2 or degree[j] < 2:
            continue
        key = tuple(sorted((elements[i].upper(), elements[j].upper())))
        d = float(np.linalg.norm(coords[i] - coords[j]))
        if strict and d < SINGLE_BOND_MIN.get(key, 0.0):
            flagged.append(((i, j), round(d, 3)))
        else:
            free.append((i, j))
    return free, flagged


def fragment_tree(n_atoms: int, bonds, cuts):
    """Label atoms by rigid fragment when the molecule is cut at ``cuts``."""
    cutset = {frozenset(b) for b in cuts}
    adj: Dict[int, List[int]] = {i: [] for i in range(n_atoms)}
    for i, j in bonds:
        if frozenset((i, j)) in cutset:
            continue
        adj[i].append(j)
        adj[j].append(i)
    frag = [-1] * n_atoms
    nf = 0
    for s in range(n_atoms):
        if frag[s] != -1:
            continue
        q = deque([s])
        frag[s] = nf
        while q:
            u = q.popleft()
            for v in adj[u]:
                if frag[v] == -1:
                    frag[v] = nf
                    q.append(v)
        nf += 1
    tree: Dict[int, List[Tuple[int, Tuple[int, int]]]] = {f: [] for f in range(nf)}
    for i, j in cuts:
        tree[frag[i]].append((frag[j], (i, j)))
        tree[frag[j]].append((frag[i], (j, i)))
    return frag, nf, tree


def tree_path(tree, src: int, dst: int):
    """Fragment path src -> dst; returns (fragments, bonds)."""
    prev = {src: None}
    q = deque([src])
    while q:
        u = q.popleft()
        if u == dst:
            break
        for v, bond in tree[u]:
            if v not in prev:
                prev[v] = (u, bond)
                q.append(v)
    if dst not in prev:
        raise ValueError("fragments are not connected through rotatable bonds")
    frags, bds = [dst], []
    cur = dst
    while prev[cur] is not None:
        u, bond = prev[cur]
        bds.append(bond)
        frags.append(u)
        cur = u
    return frags[::-1], bds[::-1]


def farthest_fragment(tree, src: int) -> int:
    """Fragment at the greatest number of torsions from ``src``."""
    seen = {src: 0}
    q = deque([src])
    last = src
    while q:
        u = q.popleft()
        last = u
        for v, _b in tree[u]:
            if v not in seen:
                seen[v] = seen[u] + 1
                q.append(v)
    return max(seen, key=lambda f: (seen[f], -f))


def best_triangle(coords, candidates):
    """Three atoms maximising triangle area (well spread, non-collinear)."""
    coords = np.asarray(coords, float)
    best = (-1.0, None)
    for tri in itertools.combinations(candidates, 3):
        a, b, c = (coords[i] for i in tri)
        area = 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))
        if area > best[0]:
            best = (area, tri)
    return best[1], best[0]


def triangle_area(points) -> float:
    p = np.asarray(points, float)
    return 0.5 * float(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])))
