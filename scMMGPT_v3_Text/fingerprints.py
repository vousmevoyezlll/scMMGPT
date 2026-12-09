"""Learn molecular fingerprints and redistribute candidate mass within RNA parents."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from .kg_uot import knn_indices, normalized_log, scaled_dense, smooth_batched

METHODS = ('KG_UOT', 'KG_UOT_gene_fingerprint')

SEED = 20261202


PARENTS = 12


MIN_CHILD = 50


DETECT = .01


MAX_GENES = 24


LOG_WEIGHT = 1.


def positive_fraction(matrix):
    return np.asarray((matrix > 0).mean(axis=0)).ravel()


def fingerprint(parent, child, discovery, matrix, observable, names, limit,
                index, original_markers):
    """Rank sibling contrasts by reproducible signed effects across two RNA halves."""
    contrasts, records = [], []
    for label in np.unique(child[parent]):
        member = parent[child[parent] == label]
        sibling = parent[child[parent] != label]
        if min(len(member), len(sibling)) < MIN_CHILD:
            continue
        effects = []
        for half in (0, 1):
            inside = member[discovery[member] == half]
            outside = sibling[discovery[sibling] == half]
            effects.append(np.asarray(matrix[inside].mean(axis=0) -
                                      matrix[outside].mean(axis=0)).ravel())
        both = (np.sign(effects[0]) == np.sign(effects[1])) & observable
        strength = np.minimum(np.abs(effects[0]), np.abs(effects[1]))
        eligible = np.flatnonzero(both & (strength > 0))
        chosen = eligible[np.argsort(-strength[eligible], kind='stable')[:limit]]
        if len(chosen) < 3:
            continue
        weight = np.sign(effects[0][chosen]) * strength[chosen]
        weight /= np.linalg.norm(weight)
        contrasts.append((chosen, weight.astype(np.float32)))
        for feature, w in zip(chosen, weight):
            name = names[feature]
            records.append(dict(parent=index, child=int(label), child_n=len(member),
                                sibling_n=len(sibling), channel='gene', feature=name,
                                weight=float(w), RNA_effect_half1=float(effects[0][feature]),
                                RNA_effect_half2=float(effects[1][feature]),
                                in_external_marker_csv=name in original_markers,
                                tf_targets=None))
    return contrasts, records


def project(matrix, contrasts):
    return np.column_stack([np.asarray(matrix[:, ids] @ weight).ravel()
                            for ids, weight in contrasts])


def channel_score(rna, atac, ids, parent_mass, candidates, allowed):
    """Compare deviations from parent-specific background in each modality."""
    if not rna.shape[1] or parent_mass.sum() < 10:
        return np.zeros(candidates.shape, dtype=np.float32)
    rmean = rna[ids].mean(axis=0)
    amean = np.average(atac, weights=parent_mass, axis=0)
    rstd = np.sqrt(np.mean((rna[ids] - rmean)**2, axis=0))
    astd = np.sqrt(np.average((atac - amean)**2, weights=parent_mass, axis=0))
    r = np.clip((rna - rmean) / np.maximum(rstd, .35), -3., 3.)
    a = np.clip((atac - amean) / np.maximum(astd, .35), -3., 3.)
    if r.shape[1] > 1:
        sim = np.sum(normalize(a)[:, None, :] * normalize(r)[candidates], axis=2)
    else:
        sim = np.tanh(a[:, 0, None]) * np.tanh(r[:, 0][candidates])
    return np.where(allowed, sim, 0.).astype(np.float32)


def redistribute(weights, sim, candidate_parent, parent_mass):
    """Update only within parent and enforce exactly the original parent mass."""
    result = np.empty_like(weights)
    for parent in range(parent_mass.shape[1]):
        allowed = candidate_parent == parent
        tilted = np.where(allowed, weights * np.exp(LOG_WEIGHT * sim), 0.)
        total = tilted.sum(axis=1, keepdims=True)
        calibrated = np.divide(tilted * parent_mass[:, parent, None], total,
                               out=np.zeros_like(tilted), where=total > 0)
        result[allowed] = calibrated[allowed]
        np.testing.assert_allclose(calibrated.sum(axis=1), parent_mass[:, parent],
                                   atol=3e-7, rtol=0.)
    return result


def project_discovery_view(matrix, contrasts):
    """Use the same RNA-discovered weights on each modality's standardized features."""
    used = np.unique(np.concatenate([idx for idx, _ in contrasts]))
    loc = {ix: j for j, ix in enumerate(used)}
    standardized = scaled_dense(matrix[:, used])
    return project(standardized, [(np.array([loc[ix] for ix in idx]), w)
                                  for idx, w in contrasts])


def infer(inputs, transport_path, vectors_path, output):
    """Use molecular arrays and transport only. Annotation is read by evaluation."""
    inputs, output = Path(inputs), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with np.load(transport_path) as data:
        candidates, weights = data['references'], data['baseline_weights']
    with np.load(vectors_path) as vectors:
        latent = vectors['rna']
    lsi = np.load(inputs / 'atac_lsi.npy')
    if len(candidates) != len(lsi) or candidates.min() < 0 or candidates.max() >= len(latent):
        raise ValueError('Frozen RNA/ATAC input dimensions are inconsistent')
    r_neighbors, a_neighbors = knn_indices(latent, 30), knn_indices(lsi, 30)
    coarse = KMeans(n_clusters=PARENTS, n_init=10, random_state=SEED).fit_predict(latent)
    candidate_parent = coarse[candidates]
    parent_mass = np.column_stack([
        np.sum(weights * (candidate_parent == parent), axis=1) for parent in range(PARENTS)
    ])
    genes = np.load(inputs / 'genes.npy')
    marker_genes = set(pd.read_csv(inputs / 'marker_program_edges.csv', usecols=['gene']).gene)
    rna, nearest, cis = [normalized_log(sparse.load_npz(inputs / name)) for name in
                         ('rna_counts.npz', 'nearest_counts.npz', 'cis_counts.npz')]
    if rna.shape != (len(latent), len(genes)) or nearest.shape != cis.shape or nearest.shape != (len(lsi), len(genes)):
        raise ValueError('Molecular matrices must follow the frozen row order and common gene axis')
    observable = (
        (positive_fraction(rna) >= DETECT)
        & (np.maximum(positive_fraction(nearest), positive_fraction(cis)) >= DETECT)
        & np.array([not g.startswith(('RPL', 'RPS', 'MT-')) for g in genes])
    )
    squared = rna.copy()
    squared.data **= 2
    sd = np.sqrt(np.maximum(np.asarray(squared.mean(0)).ravel() -
                            np.asarray(rna.mean(0)).ravel() ** 2, .2 ** 2))
    del squared
    discovery_gene = (rna @ sparse.diags(1 / sd)).tocsr()
    gene_similarity = np.zeros_like(weights)
    child = np.full(len(coarse), -1, dtype=np.int32)
    discovery = np.zeros(len(coarse), dtype=np.int8)
    rng = np.random.default_rng(SEED)
    records = []

    for parent in range(PARENTS):
        ids = np.flatnonzero(coarse == parent)
        children = min(8, len(ids) // 120)
        if children < 2:
            continue
        child[ids] = KMeans(
            n_clusters=children, n_init=10, random_state=SEED + parent
        ).fit_predict(latent[ids])
        for label in range(children):
            shuffled = rng.permutation(ids[child[ids] == label])
            discovery[shuffled[1::2]] = 1
        contrast, rows = fingerprint(ids, child, discovery, discovery_gene, observable,
                                     genes, MAX_GENES, parent, marker_genes)
        records.extend(rows)
        if not contrast:
            continue
        r = project_discovery_view(rna, contrast)
        a = (.75 * project_discovery_view(nearest, contrast)
             + .25 * project_discovery_view(cis, contrast))
        r = smooth_batched(r, r_neighbors)
        a = smooth_batched(a, a_neighbors)
        gene_similarity += channel_score(
            r, a, ids, parent_mass[:, parent], candidates, candidate_parent == parent)
        print(f'RNA parent {parent + 1}/{PARENTS}: {len(ids)} cells', flush=True)

    if not records:
        raise ValueError('No usable fingerprints')
    prediction = {
        METHODS[0]: weights,
        METHODS[1]: redistribute(weights, gene_similarity, candidate_parent, parent_mass),
    }
    pd.DataFrame(records).to_csv(output / 'fingerprint_features.csv', index=False)
    np.savez_compressed(output / 'blind_predictions.npz', references=candidates, RNA_parent=coarse,
                        RNA_child=child, ATAC_parent_mass=parent_mass, **prediction)
