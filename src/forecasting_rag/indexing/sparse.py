"""BM25 with the methodology's positive IDF and shared lexical tokenizer."""
from collections import Counter
import math
import re
from ..models import ScoredItem
from ..runtime.artifacts import read_json, write_json


def tokenize(text):
    # Preserve technical tokens such as CNN-LSTM; no stemming or stopword removal.
    return re.findall(r'[^\W_]+(?:[-_][^\W_]+)*', text.casefold(), re.UNICODE)


class BM25Index:
    def __init__(self, ids, term_counts, k1=1.2, b=0.75):
        self.ids = list(ids)
        self.term_counts = term_counts
        self.k1, self.b = k1, b
        self.lengths = [sum(counts.values()) for counts in term_counts]
        self.average_length = sum(self.lengths) / len(ids) if ids else 0.0
        self.postings = {}
        for index, counts in enumerate(term_counts):
            for term, count in counts.items():
                self.postings.setdefault(term, []).append((index, count))

    @classmethod
    def build(cls, chunks, k1=1.2, b=0.75):
        return cls([c.id for c in chunks], [dict(Counter(tokenize(c.text))) for c in chunks], k1, b)

    def search(self, query, top_k=30):
        if not self.ids or not self.average_length or top_k <= 0:
            return []
        scores = {}
        for term in tokenize(query):
            postings = self.postings.get(term, [])
            idf = math.log(1 + (len(self.ids) - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, frequency in postings:
                normalizer = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.average_length)
                scores[index] = scores.get(index, 0.0) + idf * frequency * (self.k1 + 1) / (frequency + normalizer)
        ranked = sorted(scores, key=lambda i: (-scores[i], self.ids[i]))[:top_k]
        return [ScoredItem(self.ids[i], scores[i], rank) for rank, i in enumerate(ranked, 1)]

    def save(self, path):
        write_json(path, {'version': 1, 'tokenizer': 'technical_words_v1', 'ids': self.ids,
                          'term_counts': self.term_counts, 'k1': self.k1, 'b': self.b})

    @classmethod
    def load(cls, path):
        data = read_json(path)
        if data['version'] != 1 or data['tokenizer'] != 'technical_words_v1':
            raise ValueError('Unsupported BM25 index format')
        return cls(data['ids'], data['term_counts'], data['k1'], data['b'])
