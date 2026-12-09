"""Project annotated ATAC peaks and motifs into the RNA gene axis from Base-KG tables."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from .kg_uot import SEED


def alias_resolver(table,known):
    """Only unambiguous aliases pointing to a measured RNA symbol; exact wins."""
    mapping=defaultdict(set)
    for row in table.itertuples(index=False):
        gene=str(row.gene).strip().upper()
        if gene in known:mapping[str(row.alias).strip().upper()].add(gene)
    def resolve(token):
        token=str(token).strip().upper()
        if token in known:return token
        matches=mapping.get(token,set())
        return next(iter(matches)) if len(matches)==1 else None
    return resolve


def read_rows(path, positions):
    import anndata as ad

    annotated = ad.read_h5ad(path, backed='r')
    try:
        order = np.argsort(positions)
        rows = sparse.csr_matrix(annotated[positions[order], :].X, dtype=np.float32)
        return rows[np.argsort(order)]
    finally:
        annotated.file.close()


def prepare(rna_path, atac_path, src, graphpath, inp):
    """Prepare independent, permuted rows. Read only feature and matrix inputs."""
    import h5py
    import networkx as nx
    from anndata.io import read_elem

    src, inp = Path(src), Path(inp)
    inp.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    with h5py.File(rna_path) as f:
        rv = read_elem(f['var'])
        rp = rng.permutation(len(f['obs'][f['obs'].attrs['_index']]))
    with h5py.File(atac_path) as f:
        av = read_elem(f['var'])
        ap = rng.permutation(len(f['obs'][f['obs'].attrs['_index']]))
        motif_names = read_elem(f['uns/motif_names'])
        raw_motif = np.asarray(f['obsm/motif_freq'], dtype=np.float32)
    r = read_rows(rna_path, rp)
    a = read_rows(atac_path, ap)
    a.eliminate_zeros();a.data[:]=1.;motif=raw_motif[ap]
    genes=rv.index.astype(str).str.upper().to_numpy(dtype=str)
    if len(set(genes))!=len(genes):raise ValueError('Ambiguous RNA symbols')
    gi={g:i for i,g in enumerate(genes)};peaks=av.index.astype(str).to_numpy(dtype=str);pi={p:i for i,p in enumerate(peaks)}
    resolve=alias_resolver(pd.read_csv(src/'alias_edges_gene.csv',dtype=str),set(genes))
    rows=[];cols=[];vals=[]
    for i,(g,d) in enumerate(zip(av.Nearest_Gene,av.Distance_to_TSS)):
        gene=resolve(g)
        if gene is not None and pd.notna(d):rows.append(i);cols.append(gi[gene]);vals.append(np.exp(-abs(float(d))/50000))
    near=sparse.csr_matrix((vals,(rows,cols)),shape=(a.shape[1],r.shape[1]),dtype=np.float32)
    near=near@sparse.diags(1/np.sqrt(np.maximum(np.asarray(near.sum(0)).ravel(),1)))
    graph=nx.read_graphml(graphpath);edges=[]
    for u,v,e in graph.edges(data=True):
        if u in pi and e.get('type')=='rev' and float(e.get('sign',0))==1:
            g=resolve(v)
            if g is not None:edges.append((u,g,float(e.get('weight',0))))
    pg=pd.DataFrame(edges,columns=['peak','gene','weight']).drop_duplicates(['peak','gene'])
    pg.insert(0,'edge_id',[f'P{i:06d}' for i in range(len(pg))]);pg.to_csv(inp/'peak_gene.csv.gz',index=False)
    cis=sparse.csr_matrix((pg.weight,([pi[p] for p in pg.peak],[gi[g] for g in pg.gene])),shape=near.shape,dtype=np.float32)
    cis=cis@sparse.diags(1/np.sqrt(np.maximum(np.asarray(cis.sum(0)).ravel(),1)))
    tf=[]
    for file,sign in [('motif_edges_gene_stimulation.csv',1),('motif_edges_gene_inhibition.csv',-1)]:
        d=pd.read_csv(src/file,dtype=str)
        for i,row in enumerate(d.itertuples(index=False)):
            g=resolve(row.gene);t=resolve(row.motif) or str(row.motif).strip().upper()
            if g is not None:tf.append(dict(edge_id=('A' if sign>0 else 'I')+f'{i:06d}',tf=t,gene=g,sign=sign,source=file,source_row=i+2))
    tf=pd.DataFrame(tf).drop_duplicates(['tf','gene','sign']);tf.to_csv(inp/'TF_gene.csv',index=False)
    bytf=defaultdict(list)
    for row in tf.itertuples(index=False):bytf[row.tf].append((row.gene,row.sign))
    rows=[];cols=[];vals=[];motif_links=[]
    for i,name in enumerate(motif_names):
        names={resolve(t) or t.strip().upper() for t in re.split('[,;]',str(name)) if t.strip()}
        for t in names:
            motif_links.append(dict(motif_index=i,tf=t))
            for g,sign in bytf.get(t,[]):rows.append(i);cols.append(gi[g]);vals.append(sign/np.sqrt(max(1,len(bytf[t]))*len(names)))
    tg=sparse.csr_matrix((vals,(rows,cols)),shape=(len(motif_names),len(genes)),dtype=np.float32)
    tg=tg@sparse.diags(1/np.maximum(np.sqrt(np.asarray(abs(tg).sum(0)).ravel()),1))
    pd.DataFrame(motif_links).to_csv(inp/'motif_TF.csv',index=False)
    mt=pd.read_csv(src/'gene_edges_celltype.csv',dtype=str);mt['source_row']=np.arange(len(mt))+2
    mt['gene']=mt.gene.map(resolve);mt=mt.dropna(subset=['gene']).drop_duplicates(['gene','relation','cell_type'])
    mt['cell_type']=mt.cell_type.str.strip() # Exact ontology strings; never substring canonicalization.
    mt.insert(0,'edge_id',['M'+f'{i:06d}' for i in range(len(mt))])
    mt['program_id'] = mt.cell_type.map(lambda name: 'PG_' + hashlib.sha256(name.encode()).hexdigest()[:12])
    mt.rename(columns={'cell_type': 'program_name'}).to_csv(inp/'marker_program_edges.csv', index=False)
    sparse.save_npz(inp/'rna_counts.npz',r);sparse.save_npz(inp/'atac_binary.npz',a)
    sparse.save_npz(inp/'nearest_counts.npz',(a@near).tocsr());sparse.save_npz(inp/'cis_counts.npz',(a@cis).tocsr())
    sparse.save_npz(inp/'motif_target.npz',tg);np.save(inp/'motif_signal.npy',motif)
    np.save(inp/'genes.npy',genes);np.save(inp/'peaks.npy',peaks)
    lsi=TruncatedSVD(n_components=65,random_state=SEED).fit_transform(TfidfTransformer(sublinear_tf=True).fit_transform(a))[:,1:]
    np.save(inp/'atac_lsi.npy',lsi.astype(np.float32))


def prepare_evaluation_key(rna_path, atac_path, output, exclude_same_nucleus):
    """Build evaluation metadata separately, in the deterministic prepared order."""
    import h5py
    from anndata.io import read_elem

    rng = np.random.default_rng(SEED)
    with h5py.File(rna_path) as f:
        rna_obs = read_elem(f['obs'])
    with h5py.File(atac_path) as f:
        atac_obs = read_elem(f['obs'])
    rna_obs = rna_obs.iloc[rng.permutation(len(rna_obs))]
    atac_obs = atac_obs.iloc[rng.permutation(len(atac_obs))]
    pair = rna_obs.index.get_indexer(atac_obs.index).tolist() if exclude_same_nucleus else None
    Path(output).write_text(json.dumps({
        'rna_truth': rna_obs.cell_type.astype(str).tolist(),
        'atac_truth': atac_obs.cell_type.astype(str).tolist(),
        'true_reference_index': pair,
    }) + '\n')
