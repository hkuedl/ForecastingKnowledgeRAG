"""Conservative complete-link grouping: every merged pair must be adjudicated equivalent."""
from ..models import NormalizedConcept, stable_id, to_dict
from .candidates import pair_id


def cluster_concepts(concepts, candidates, adjudicator):
    by_id = {c['id']: c for c in concepts}
    groups = {c['id']: {c['id']} for c in concepts}
    owner = {c['id']: c['id'] for c in concepts}
    rejected = []
    for candidate in candidates:
        left, right = candidate['left_id'], candidate['right_id']
        a, b = owner[left], owner[right]
        if a == b:
            continue
        pairs = [(u, v) for u in sorted(groups[a]) for v in sorted(groups[b])]
        # A known non-equivalence already rules out the proposed group merge.
        known = [adjudicator.decisions.get(pair_id(u, v)) for u, v in pairs]
        if not any(d is not None and d['status'] != 'equivalent' for d in known):
            adjudicator.judge(pairs)
        if not all(adjudicator.decisions.get(pair_id(u, v), {}).get('status') == 'equivalent'
                   for u, v in pairs):
            rejected.append({'candidate_pair_id': candidate['id'], 'reason': 'group_not_pairwise_equivalent'})
            continue
        merged = groups.pop(a) | groups.pop(b)
        root = min(merged)
        groups[root] = merged
        for member in merged:
            owner[member] = root
    normalized, mapping = [], []
    for members in sorted(groups.values(), key=lambda group: min(group)):
        ids = sorted(members)
        category = by_id[ids[0]]['category']
        if len(ids) == 1:
            name, description = by_id[ids[0]]['name'], by_id[ids[0]]['description']
            rationale = 'No fully adjudicated equivalent cross-paper group; retain local identity.'
            status = 'singleton'
        else:
            decision = adjudicator.decisions[pair_id(ids[0], ids[1])]
            name, description, rationale = decision['canonical_name'], decision['description'], decision['reason']
            status = 'equivalent'
        node = NormalizedConcept(stable_id('normalized', category, ids), category, name,
                                 description, ids, status, rationale)
        normalized.append(to_dict(node))
        mapping.extend({'raw_concept_id': raw_id, 'normalized_concept_id': node.id,
                        'category': category, 'status': status} for raw_id in ids)
    return normalized, mapping, rejected
