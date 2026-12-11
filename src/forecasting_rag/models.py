"""Shared records for offline knowledge construction and online assistance.

Offsets refer to Python character positions in the frozen source Markdown and
use half-open intervals [start, end). IDs are assigned by the producing stage.
"""
from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Literal

Category = Literal['Scenario', 'Challenge', 'Method', 'Technique']
Task = Literal['qa', 'recommendation']
RelationType = Literal['evaluated_in', 'addresses', 'uses', 'reported_in',
                       'normalized_as', 'has_instance']

# Only these paper-local domain transitions may be extracted from literature.
DOMAIN_RELATIONS = {
    ('Method', 'evaluated_in', 'Scenario'),
    ('Method', 'addresses', 'Challenge'),
    ('Method', 'uses', 'Technique'),
    ('Technique', 'addresses', 'Challenge'),
}
SCHEMA_VERSION = '1.0'


def stable_id(kind: str, *identity: object) -> str:
    """Hash explicit identity fields; include source/version when they change meaning."""
    payload = json.dumps(identity, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), allow_nan=False)
    return f'{kind}:{hashlib.sha256(payload.encode()).hexdigest()[:24]}'


def to_dict(record) -> dict:
    """Convert a dataclass record to a JSON-compatible mapping."""
    return asdict(record)


@dataclass
class Paper:
    id: str
    title: str
    markdown_path: str
    source_sha256: str
    pdf_path: str | None = None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None


@dataclass
class EvidenceSpan:
    paper_id: str
    pages: list[int]
    quote: str
    paragraph_ids: list[str] = field(default_factory=list)
    start: int | None = None
    end: int | None = None


@dataclass
class Section:
    id: str
    paper_id: str
    title: str
    path: list[str]
    paragraph_ids: list[str]
    parent_id: str | None = None


@dataclass
class Paragraph:
    id: str
    paper_id: str
    text: str
    pages: list[int]
    start: int
    end: int
    section_id: str | None = None


@dataclass
class Chunk:
    id: str
    paper_id: str
    section_id: str
    text: str
    paragraph_ids: list[str]
    pages: list[int]
    spans: list[EvidenceSpan]
    token_count: int


@dataclass
class ScenarioAttributes:
    prediction_target: str = 'not_reported'
    forecasting_horizon: str = 'not_reported'
    temporal_resolution: str = 'not_reported'
    aggregation_level: str = 'not_reported'
    data_conditions: str = 'not_reported'
    experimental_time_range: str = 'not_reported'


@dataclass
class ChallengeAttributes:
    technical_problem: str = 'not_reported'
    observed_limitation: str = 'not_reported'


@dataclass
class MethodAttributes:
    architecture: str = 'not_reported'
    component_integration: str = 'not_reported'


@dataclass
class TechniqueAttributes:
    mechanism: str = 'not_reported'
    role: str = 'not_reported'


Attributes = ScenarioAttributes | ChallengeAttributes | MethodAttributes | TechniqueAttributes
ATTRIBUTE_TYPES = {
    'Scenario': ScenarioAttributes, 'Challenge': ChallengeAttributes,
    'Method': MethodAttributes, 'Technique': TechniqueAttributes,
}


@dataclass
class RawConcept:
    id: str
    paper_id: str
    category: Category
    name: str
    description: str
    attributes: Attributes
    evidence: list[EvidenceSpan]

    def __post_init__(self):
        if self.category not in ATTRIBUTE_TYPES or not isinstance(
                self.attributes, ATTRIBUTE_TYPES[self.category]):
            raise ValueError('Concept category and attributes must agree')
        if not self.evidence:
            raise ValueError('Raw concepts require source evidence')


@dataclass
class NormalizedConcept:
    id: str
    category: Category
    name: str
    description: str
    member_ids: list[str]
    adjudication: Literal['equivalent', 'singleton']
    rationale: str


@dataclass
class Relation:
    id: str
    source_id: str
    relation: RelationType
    target_id: str
    kind: Literal['domain', 'provenance', 'normalization']
    paper_id: str | None = None
    evidence: list[EvidenceSpan] = field(default_factory=list)

    def __post_init__(self):
        if self.kind == 'domain' and (not self.evidence or self.paper_id is None):
            raise ValueError('Domain relations require paper ID and evidence')
        allowed = {'domain': {'evaluated_in', 'addresses', 'uses'},
                   'provenance': {'reported_in'},
                   'normalization': {'normalized_as', 'has_instance'}}
        if self.relation not in allowed.get(self.kind, set()):
            raise ValueError('Relation kind and type must agree')


@dataclass
class ChunkConceptLink:
    chunk_id: str
    concept_id: str
    raw_concept_id: str
    paper_id: str
    link_method: Literal['source_span', 'quote', 'semantic', 'inherited']
    validation_status: Literal['located', 'candidate', 'verified']
    evidence: list[EvidenceSpan] = field(default_factory=list)
    similarity: float | None = None


@dataclass
class ConceptQuery:
    text: str
    category: Category


@dataclass
class RelationQuery:
    source_category: Category
    relation: Literal['evaluated_in', 'addresses', 'uses']
    target_category: Category

    def __post_init__(self):
        if (self.source_category, self.relation, self.target_category) not in DOMAIN_RELATIONS:
            raise ValueError('Unsupported domain relation query')


@dataclass
class QueryAnalysis:
    original_query: str
    rewritten_query: str
    task: Task
    concept_queries: list[ConceptQuery] = field(default_factory=list)
    relation_queries: list[RelationQuery] = field(default_factory=list)
    constraints: dict[str, str] = field(default_factory=dict)


@dataclass
class ScoredItem:
    id: str
    score: float
    rank: int


@dataclass
class EvidenceBundle:
    query: QueryAnalysis
    chunks: list[Chunk] = field(default_factory=list)
    raw_concepts: list[RawConcept] = field(default_factory=list)
    normalized_concepts: list[NormalizedConcept] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    links: list[ChunkConceptLink] = field(default_factory=list)
    papers: list[Paper] = field(default_factory=list)
    chunk_origins: dict[str, list[str]] = field(default_factory=dict)
    section_paths: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class Claim:
    text: str
    supporting_chunk_ids: list[str]
    supporting_relation_ids: list[str] = field(default_factory=list)


@dataclass
class Recommendation:
    method_id: str | None
    rationale: str
    applicability: str
    tradeoffs: list[str]
    supporting_chunk_ids: list[str]
    limitations: list[str] = field(default_factory=list)
    method_name: str | None = None


@dataclass
class Answer:
    task: Task
    summary: str
    claims: list[Claim]
    recommendations: list[Recommendation] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
