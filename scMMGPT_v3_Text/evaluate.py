"""Evaluate subtype transfer after the unpaired alignment is fixed."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, adjusted_mutual_info_score, adjusted_rand_score,
    f1_score, normalized_mutual_info_score, precision_score, recall_score,
)

from .fingerprints import METHODS


def read_calls(predictions, evaluation_key):
    key = json.loads(evaluation_key.read_text())
    y = np.asarray(key['atac_truth'])
    reference_labels = np.asarray(key['rna_truth'])
    pair = key.get('true_reference_index')
    tables = []
    with np.load(predictions) as z:
        refs = z['references']
        if len(refs) != len(y) or refs.min() < 0 or refs.max() >= len(reference_labels):
            raise ValueError('Evaluation rows do not agree with predictions')
        for method in METHODS:
            scores = z[method]
            if pair is not None:
                pair = np.asarray(pair)
                if pair.shape != y.shape:
                    raise ValueError('Same-nucleus evaluation key has the wrong row count')
                scores = np.where(refs == pair[:, None], -np.inf, scores)
            if not np.isfinite(scores).any(axis=1).all():
                raise ValueError('A query has no eligible RNA candidate')
            index = refs[np.arange(len(y)), scores.argmax(1)]
            tables.append(pd.DataFrame({
                'method': method, 'ATAC_index': np.arange(len(y)), 'RNA_index': index,
                'truth': y, 'prediction': reference_labels[index],
            }))
    return pd.concat(tables, ignore_index=True)


def evaluate(output, matches=None, predictions=None, key=None):
    table = pd.read_csv(matches) if matches else read_calls(predictions, key)
    rows = []
    for name, calls in table.groupby('method', sort=False):
        y, pred = calls.truth, calls.prediction
        rows.append(dict(
            method=name, readout='another_RNA', n=len(y),
            accuracy=accuracy_score(y, pred),
            macro_f1=f1_score(y, pred, average='macro', zero_division=0),
            weighted_f1=f1_score(y, pred, average='weighted', zero_division=0),
            macro_precision=precision_score(y, pred, average='macro', zero_division=0),
            macro_recall=recall_score(y, pred, average='macro', zero_division=0),
            balanced_accuracy=recall_score(y, pred, average='macro', labels=np.unique(y), zero_division=0),
            ari_labels=adjusted_rand_score(y, pred),
            ami_labels=adjusted_mutual_info_score(y, pred),
            NMI=normalized_mutual_info_score(y, pred),
        ))
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
