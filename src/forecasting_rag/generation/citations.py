"""Render citations from retrieved metadata rather than model-generated references."""


def render_answer(answer, bundle):
    chunks = {c.id: c for c in bundle.chunks}
    papers = {p.id: p for p in bundle.papers}
    methods = {c.id: c.name for c in bundle.raw_concepts + bundle.normalized_concepts}
    used = []
    def cite(ids):
        labels = []
        for chunk_id in dict.fromkeys(ids):
            if chunk_id not in used:
                used.append(chunk_id)
            labels.append(f'[{used.index(chunk_id) + 1}]')
        return ' '.join(labels)
    all_support = [chunk_id for item in answer.claims + answer.recommendations for chunk_id in item.supporting_chunk_ids]
    summary_citations = cite(all_support)
    lines = [answer.summary + (' ' + summary_citations if summary_citations else '')]
    if answer.claims:
        lines.append('')
        lines.extend(f'- {claim.text} {cite(claim.supporting_chunk_ids)}' for claim in answer.claims)
    for recommendation in answer.recommendations:
        lines.extend(['', f"**{methods.get(recommendation.method_id, recommendation.method_name)}** {cite(recommendation.supporting_chunk_ids)}",
                      recommendation.rationale, '', recommendation.applicability])
        if recommendation.tradeoffs:
            lines.append('')
            lines.extend(f'- {item}' for item in recommendation.tradeoffs)
        if recommendation.limitations:
            lines.append('')
            lines.extend(f'- {item}' for item in recommendation.limitations)
    if answer.limitations:
        lines.append('')
        lines.extend(f'- {item}' for item in answer.limitations)
    references = []
    for number, chunk_id in enumerate(used, 1):
        chunk = chunks[chunk_id]
        paper = papers[chunk.paper_id]
        section = ' > '.join(bundle.section_paths.get(chunk.section_id, [])) or chunk.section_id
        reference = {'number': number, 'chunk_id': chunk_id, 'paper_id': paper.id, 'title': paper.title,
                     'authors': paper.authors, 'year': paper.year, 'doi': paper.doi,
                     'section': section, 'pages': chunk.pages,
                     'pdf_path': paper.pdf_path, 'markdown_path': paper.markdown_path}
        references.append(reference)
        suffix = (f' ({paper.year})' if paper.year else '') + ', pp. ' + ', '.join(map(str, chunk.pages))
        lines.append(f'\n[{number}] {paper.title}{suffix}; {section}.' + (f' DOI: {paper.doi}' if paper.doi else ''))
    return '\n'.join(lines).strip() + '\n', references
