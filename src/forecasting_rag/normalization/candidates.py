"""Category-local semantic and exact-name candidate recall; no automatic merges."""
import re
import unicodedata
import numpy as np
from ..models import stable_id


def pair_id(left, right):
    return stable_id('pair', *sorted((left, right)))


def name_key(name):
    return re.sub(r'[^\w]+', ' ', unicodedata.normalize('NFKC', name).casefold()).strip()


def recall_candidates(concepts, index, top_k=10):
    if index.ids != [c['id'] for c in concepts]:
        raise ValueError('Concept vectors do not match candidate records')
    vectors = index.vectors / np.linalg.norm(index.vectors, axis=1, keepdims=True)
    candidates = {}
    categories = sorted({c['category'] for c in concepts})
    for category in categories:
        positions = [i for i, c in enumerate(concepts) if c['category'] == category]
        # Score one query at a time rather than materializing an all-concept matrix.
        for i in positions:
            other = [j for j in positions if concepts[j]['paper_id'] != concepts[i]['paper_id']]
            scores = {j: float(vectors[j] @ vectors[i]) for j in other}
            nearest = sorted(other, key=lambda j: (-scores[j], concepts[j]['id']))[:top_k]
            exact = [j for j in other if name_key(concepts[i]['name']) == name_key(concepts[j]['name'])]
            for j in set(nearest + exact):
                left, right = sorted((concepts[i]['id'], concepts[j]['id']))
                key = pair_id(left, right)
                candidates[key] = {'id': key, 'left_id': left, 'right_id': right,
                                   'category': category, 'similarity': scores[j],
                                   'exact_name': name_key(concepts[i]['name']) == name_key(concepts[j]['name'])}
    return sorted(candidates.values(), key=lambda p: (not p['exact_name'], -p['similarity'], p['id']))
