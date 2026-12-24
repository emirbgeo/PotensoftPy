"""Cell summarisation: blocks of similar cells and model smoothing.

``blocks`` joins neighbouring cells whose values differ by less than
``contrast`` (model units) into one block, from ``start_layer`` down; the
labels feed the 'Blocks' inversion, which then fits one value per block.
``smooth`` averages each cell with its neighbours, down to ``end_layer``.
``magic_wand`` selects the cells connected to a seed cell within a
tolerance (model editor).
"""
from __future__ import annotations

from collections import deque

import numpy as np


def _graph(mesh):
    """Neighbour function and layer size of a mesh (2-D: 4 neighbours; 3-D meshes: from mesh.neighbours())."""
    if hasattr(mesh, "neighbours"):
        import scipy.sparse as sp
        pairs = mesh.neighbours()
        n = mesh.n
        a = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        a = (a + a.T).tocsr()
        ptr, ind = a.indptr, a.indices
        return (lambda i: ind[ptr[i]:ptr[i + 1]]), n // mesh.nl, mesh.n
    nc, nl = mesh.nc, mesh.nl
    return (lambda i: _neighbours(nc, nl, i)), nc, nc * nl


def _neighbours(nc, nl, i):
    l, c = divmod(i, nc)
    if c > 0:
        yield i - 1
    if c < nc - 1:
        yield i + 1
    if l > 0:
        yield i - nc
    if l < nl - 1:
        yield i + nc


def blocks(mesh, values, contrast: float = 0.05, start_layer: int = 0):
    """Labels of blocks of connected cells with values within ``contrast`` of the block's seed.
    Cells above ``start_layer`` keep their own label."""
    nbr, per_layer, n = _graph(mesh)
    v = np.asarray(values, float)
    lab = -np.ones(n, int)
    nxt = 0
    first = int(start_layer) * per_layer
    for i in range(n):
        if i < first:
            lab[i] = nxt
            nxt += 1
            continue
        if lab[i] >= 0:
            continue
        seed = v[i]
        lab[i] = nxt
        q = deque([i])
        while q:
            k = q.popleft()
            for j in nbr(k):
                if j >= first and lab[j] < 0 and abs(v[j] - seed) <= contrast:
                    lab[j] = nxt
                    q.append(j)
        nxt += 1
    return lab


def block_means(values, labels):
    v = np.asarray(values, float)
    lab = np.asarray(labels, int)
    s = np.bincount(lab, weights=v)
    c = np.bincount(lab)
    return (s / np.maximum(c, 1))[lab]


def smooth(mesh, values, factor: float = 0.5, end_layer=None, passes: int = 1):
    """Weighted average of each cell with its four neighbours (weight ``factor`` for the neighbours)."""
    if hasattr(mesh, "neighbours"):
        return _smooth_graph(mesh, values, factor, end_layer, passes)
    nc, nl = mesh.nc, mesh.nl
    v = np.asarray(values, float).copy()
    last = nl if end_layer is None else min(int(end_layer) + 1, nl)
    for _ in range(max(int(passes), 1)):
        V = v.reshape(nl, nc)
        out = V.copy()
        for l in range(last):
            for c in range(nc):
                nb = []
                if c > 0:
                    nb.append(V[l, c - 1])
                if c < nc - 1:
                    nb.append(V[l, c + 1])
                if l > 0:
                    nb.append(V[l - 1, c])
                if l < nl - 1:
                    nb.append(V[l + 1, c])
                out[l, c] = (V[l, c] + factor * np.mean(nb)) / (1 + factor) if nb else V[l, c]
        v = out.ravel()
    return v


def _smooth_graph(mesh, values, factor, end_layer, passes):
    import scipy.sparse as sp
    pairs = mesh.neighbours()
    n = mesh.n
    a = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    a = (a + a.T).tocsr()
    deg = np.asarray(a.sum(axis=1)).ravel()
    per_layer = n // mesh.nl
    last = mesh.nl if end_layer is None else min(int(end_layer) + 1, mesh.nl)
    upd = np.arange(n) < last * per_layer
    v = np.asarray(values, float).copy()
    for _ in range(max(int(passes), 1)):
        mean = (a @ v) / np.maximum(deg, 1)
        new = (v + factor * mean) / (1 + factor)
        v = np.where(upd & (deg > 0), new, v)
    return v


def magic_wand(mesh, values, seed: int, tolerance: float):
    """Cells connected to ``seed`` whose values are within ``tolerance`` of the seed value."""
    nbr, _, n = _graph(mesh)
    v = np.asarray(values, float)
    sel = np.zeros(n, bool)
    sel[seed] = True
    q = deque([seed])
    while q:
        k = q.popleft()
        for j in nbr(k):
            if not sel[j] and abs(v[j] - v[seed]) <= tolerance:
                sel[j] = True
                q.append(j)
    return sel
