"""Construct KG-supported molecular views and solve relaxed optimal transport."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize, StandardScaler

SEED = 20261126
TOP_K = 64



def normalized_log(x):
    z=normalize(x,norm='l1',axis=1)*10000;z=z.tocsr();z.data=np.log1p(z.data);return z


def scaled_dense(x):
    a=x.toarray() if sparse.issparse(x) else np.asarray(x,np.float32)
    a=StandardScaler().fit_transform(a).astype(np.float32)
    return np.clip(a,-5,5)


def knn_indices(x,k):
    z=normalize(x);ix=NearestNeighbors(n_neighbors=k+1,metric='cosine',n_jobs=4).fit(z).kneighbors(z,return_distance=False)
    return np.stack([row[row!=i][:k] for i,row in enumerate(ix)])


def sinkhorn_scores(s,epsilon=.05,iterations=100):
    """Balanced soft OT; equal marginals, not known cell-to-cell correspondence."""
    logk=s/epsilon;logk-=logk.max();kernel=np.exp(logk).astype(np.float64)
    u=np.ones(s.shape[0]);v=np.ones(s.shape[1]);a=np.full(len(u),1/len(u));b=np.full(len(v),1/len(v))
    for _ in range(iterations):
        u=a/np.maximum(kernel@v,1e-300);v=b/np.maximum(kernel.T@u,1e-300)
    score=(s/epsilon+np.log(np.maximum(u,1e-300))[:,None]+np.log(np.maximum(v,1e-300))[None,:]).astype(np.float32)
    marginal_error=max(float(np.max(np.abs(u*(kernel@v)-a))),float(np.max(np.abs(v*(kernel.T@u)-b))))
    return score,marginal_error


def sparse_z_project(x,matrix):
    mu=np.asarray(x.mean(0)).ravel();sq=x.copy();sq.data**=2
    sd=np.sqrt(np.maximum(np.asarray(sq.mean(0)).ravel()-mu**2,1e-4))
    projected=(x@sparse.diags(1/sd))@matrix
    return projected.toarray().astype(np.float32)-np.asarray((mu/sd)@matrix).ravel()


def smooth_batched(x,neighbors,chunk=192):
    y=np.empty_like(x)
    for start in range(0,len(x),chunk):y[start:start+chunk]=.5*x[start:start+chunk]+.5*x[neighbors[start:start+chunk]].mean(1)
    return y


def double_center(s):
    s=np.asarray(s,np.float32)
    return s-s.mean(1,keepdims=True)-s.mean(0,keepdims=True)+s.mean()


def candidate_plan(path):
    scores = np.load(path, mmap_mode='r')
    nr, nc = scores.shape
    k = min(nc, TOP_K)
    refs = np.empty((nr, k), dtype=np.int32)
    vals = np.empty((nr, k), dtype=np.float32)
    for start in range(0, nr, 128):
        block = np.asarray(scores[start:start+128])
        if not np.isfinite(block).all():
            raise ValueError(f'Non-finite baseline score in {path}')
        idx = np.argpartition(-block, k-1, axis=1)[:, :k]
        z = np.take_along_axis(block, idx, axis=1)
        order = np.lexsort((idx, -z), axis=1)
        refs[start:start+len(block)] = np.take_along_axis(idx, order, axis=1)
        vals[start:start+len(block)] = np.take_along_axis(z, order, axis=1)
    return refs, vals, nc


def build_similarity(inputs, output, dataset):
    """Build quantitative and marker-program channels from prepared arrays."""
    inputs, output = Path(inputs), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    genes = np.load(inputs / 'genes.npy').astype(str)
    rna, nearest, cis = [
        normalized_log(sparse.load_npz(inputs / name))
        for name in ('rna_counts.npz', 'nearest_counts.npz', 'cis_counts.npz')
    ]
    mean = np.asarray(rna.mean(0)).ravel()
    squared = rna.copy()
    squared.data **= 2
    dispersion = (np.asarray(squared.mean(0)).ravel() - mean**2) / np.maximum(mean, 1e-6)
    del squared
    eligible = np.flatnonzero(
        (np.asarray((rna > 0).sum(0)).ravel() >= 20)
        & (np.asarray((nearest > 0).sum(0)).ravel() >= 20)
        & np.array([not gene.startswith(('RPL', 'RPS', 'MT-')) for gene in genes])
    )
    if len(eligible) < 64:
        raise ValueError('At least 64 eligible genes are required for the 64-dimensional model')
    bins = pd.qcut(mean[eligible], 20, labels=False, duplicates='drop')
    scores = np.zeros(len(eligible))
    for group in np.unique(bins):
        ix = np.flatnonzero(bins == group)
        if not len(ix):
            continue
        z = np.log1p(dispersion[eligible[ix]])
        scores[ix] = (z - z.mean()) / max(z.std(), 1e-6)
    chosen = eligible[np.argsort(scores, kind='stable')[-3000:]]
    zr, za, zc = [scaled_dense(x[:, chosen]) for x in (rna, nearest, cis)]

    motif = np.load(inputs / 'motif_signal.npy')
    motif = np.log1p(motif / np.maximum(motif.sum(1, keepdims=True), 1) * 10000)
    mz = StandardScaler().fit_transform(motif).astype(np.float32)
    target = sparse.load_npz(inputs / 'motif_target.npz')
    trans = mz @ target if dataset == 'PBMC' else None
    zt = scaled_dense(np.asarray(trans[:, chosen] if trans is not None else mz @ target[:, chosen]))
    svd = TruncatedSVD(n_components=64, random_state=SEED).fit(np.vstack([zr, za]))
    er, ea, ec, et = [svd.transform(x).astype(np.float32) for x in (zr, za, zc, zt)]
    del zr, za, zc, zt
    ri = knn_indices(er, 30)
    ai = knn_indices(np.load(inputs / 'atac_lsi.npy'), 30)
    nr, na, nc, nt = [
        normalize(smooth_batched(x, neighbors)).astype(np.float32)
        for x, neighbors in ((er, ri), (ea, ai), (ec, ai), (et, ai))
    ]

    marker = pd.read_csv(inputs / 'marker_program_edges.csv')
    # The PBMC archive orders program columns by the original external names.
    # These names describe KG programs, independent of any individual cell label.
    program = 'program_name' if dataset == 'PBMC' else 'program_id'
    if program not in marker:
        raise ValueError(f'Marker table must contain {program!r} for {dataset}')
    counts = marker.groupby(program).gene.nunique()
    types = sorted(counts[counts >= 3].index)
    marker = marker[marker[program].isin(types)]
    gene_index = {gene: i for i, gene in enumerate(genes)}
    program_index = {name: i for i, name in enumerate(types)}
    degrees = marker.groupby('gene')[program].nunique()
    weights = np.array([
        np.log1p(len(types) / (1 + degrees[gene])) / np.sqrt(counts[name])
        for gene, name in zip(marker.gene, marker[program])
    ], dtype=np.float32)
    gp = sparse.csr_matrix(
        (weights, ([gene_index[g] for g in marker.gene],
                   [program_index[p] for p in marker[program]])),
        shape=(len(genes), len(types)),
    )
    pr, pn, pc = [scaled_dense(sparse_z_project(x, gp)) for x in (rna, nearest, cis)]
    pt = scaled_dense(np.asarray(trans @ gp if trans is not None else mz @ (target @ gp)))
    pr = normalize(smooth_batched(pr, ri)).astype(np.float32)
    pa = normalize(smooth_batched(.65 * pn + .25 * pc + .10 * pt, ai)).astype(np.float32)
    np.savez_compressed(output / 'marker_vectors.npz', rna=nr)
    path = output / 'complete_marker_similarity.npy'
    quant = .65 * na + .25 * nc + .10 * nt
    if dataset == 'PBMC':
        # Replicate the frozen PBMC K1 branch, including its float32 centering.
        legacy_score, _ = sinkhorn_scores(.85 * (quant @ nr.T) + .15 * (pa @ pr.T))
        np.save(path, .05 * double_center(legacy_score))
    else:
        similarity = np.lib.format.open_memmap(
            path, mode='w+', dtype=np.float32, shape=(len(na), len(nr)))
        for start in range(0, len(na), 256):
            block = slice(start, start + 256)
            similarity[block] = .85 * (quant[block] @ nr.T) + .15 * (pa[block] @ pr.T)
        row = similarity.mean(1, dtype=np.float64)
        col = similarity.mean(0, dtype=np.float64)
        grand = row.mean()
        for start in range(0, len(na), 256):
            block = slice(start, start + 256)
            similarity[block] -= (row[block, None] + col[None, :] - grand).astype(np.float32)
        similarity.flush()
    return path


def transport_file(similarity, path, epsilon=.05, rho=.7, iterations=100):
    """Return log transport scores using a disk-backed kernel and relaxed marginals."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    data = np.load(similarity, mmap_mode='r')
    n, m = data.shape
    kernel_path = path.with_suffix('.kernel.npy')
    partial = path.with_suffix('.partial.npy')
    try:
        kernel = np.lib.format.open_memmap(kernel_path, mode='w+', dtype=np.float64, shape=data.shape)
        for start in range(0, n, 256):
            block = data[start:start + 256].astype(np.float64)
            kernel[start:start + 256] = np.exp(np.clip(block / epsilon, -50, 50))
        kernel.flush()
        u, v = np.ones(n), np.ones(m)
        a, b = np.full(n, 1 / n), np.full(m, 1 / m)
        for _ in range(iterations):
            u = (a / np.maximum(kernel @ v, 1e-100)) ** rho
            v = (b / np.maximum(kernel.T @ u, 1e-100)) ** rho
        score = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=data.shape)
        for start in range(0, n, 256):
            block = slice(start, start + 256)
            z = data[block].astype(np.float64)
            score[block] = z / epsilon + np.log(u[block, None]) + np.log(v[None, :])
        score.flush()
        del kernel, score
        partial.replace(path)
    finally:
        kernel_path.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)


def sparse_transport(log_scores, output):
    """Freeze the top 64 references per ATAC row and normalize their mass."""
    references, logits, _ = candidate_plan(log_scores)
    shifted = logits - logits.max(1, keepdims=True)
    weights = np.exp(shifted.astype(np.float64))
    weights /= weights.sum(1, keepdims=True)
    np.savez_compressed(output, references=references, baseline_weights=weights.astype(np.float32))
