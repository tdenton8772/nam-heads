"""The parse: the data types an NLP plugin produces and every head reads.

``ParsedDocument`` (sentences, tokens, entities, noun chunks) is what the ``nlp`` slot's
plugin returns and what heads receive in ``context["spacy_doc"]``; ``NLPService`` is the
service interface a host wraps around that plugin. The ``nlp.rule`` plugin produces these
types.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .wire_field import WireField


class Token:
    """
    A single token from parsed text.
    
    This is the standardized token representation that all NLP backends
    must produce. It contains the minimal set of attributes needed by
    the encoder heads.
    
    Exposes the property names the encoder heads read (pos_, lemma_,
    dep_, head, children, morph, etc.).
    """
    __slots__ = ('text', 'lemma', 'pos', 'tag', 'dep', 'ent_type', 'ent_iob',
                 'head_idx', 'idx', 'is_stop', 'is_punct', 'is_space',
                 'like_num', 'morph_data', 'i', '_head_token', '_doc')
    
    def __init__(
        self,
        text: str,
        lemma: str,
        pos: str,
        dep: str,
        ent_type: str,
        ent_iob: str,
        head_idx: int,
        idx: int,
        is_stop: bool = False,
        is_punct: bool = False,
        is_space: bool = False,
        like_num: bool = False,
        morph_data: Optional[Dict[str, List[str]]] = None,
        tag: str = "",
    ):
        self.text = text
        self.lemma = lemma
        self.pos = pos
        self.tag = tag
        self.dep = dep
        self.ent_type = ent_type
        self.ent_iob = ent_iob
        self.head_idx = head_idx
        self.idx = idx
        self.is_stop = is_stop
        self.is_punct = is_punct
        self.is_space = is_space
        self.like_num = like_num
        self.morph_data = morph_data or {}
        # 'i' is the token index
        self.i = idx
        # Will be set by ParsedDocument after construction
        self._head_token = None
        self._doc = None  # Reference to parent document for children access
    
    # Properties with a trailing underscore, the names the heads read
    @property
    def pos_(self) -> str:
        return self.pos

    @property
    def tag_(self) -> str:
        return self.tag

    @property
    def lemma_(self) -> str:
        return self.lemma
    
    @property
    def dep_(self) -> str:
        return self.dep
    
    @property
    def ent_type_(self) -> str:
        return self.ent_type
    
    @property
    def ent_iob_(self) -> str:
        return self.ent_iob
    
    @property
    def head(self) -> 'Token':
        """Return the syntactic head token."""
        return self._head_token if self._head_token is not None else self
    
    @property
    def children(self) -> Iterator['Token']:
        """Yield syntactic children of this token."""
        doc = self._doc
        if doc is None:
            return iter([])
        # Children are tokens whose head_idx points to this token (itself
        # excluded), in token order. Indexed once per document: scanning every
        # token on each call made per-token loops over children O(n^2).
        index = getattr(doc, "_children_index", None)
        if index is None:
            index = {}
            for t in doc.tokens:
                if t.idx != t.head_idx:
                    index.setdefault(t.head_idx, []).append(t)
            object.__setattr__(doc, "_children_index", index)
        return iter(index.get(self.idx, ()))
    
    @property
    def morph(self) -> '_MorphAnalysis':
        """Return morphological analysis."""
        return _MorphAnalysis(self.morph_data)
    
    def to_dict(self) -> dict:
        d = {
            "text": self.text, "lemma": self.lemma, "pos": self.pos,
            "tag": self.tag, "dep": self.dep, "ent_type": self.ent_type,
            "ent_iob": self.ent_iob, "head_idx": self.head_idx,
            "idx": self.idx, "is_stop": self.is_stop,
            "is_punct": self.is_punct, "is_space": self.is_space,
            "like_num": self.like_num,
        }
        if self.morph_data:
            d["morph_data"] = self.morph_data
        return d

    @classmethod
    def from_dict(cls, d: dict) -> 'Token':
        return cls(
            text=d["text"], lemma=d["lemma"], pos=d["pos"],
            dep=d["dep"], ent_type=d.get("ent_type", ""),
            ent_iob=d.get("ent_iob", "O"), head_idx=d["head_idx"],
            idx=d["idx"], is_stop=d.get("is_stop", False),
            is_punct=d.get("is_punct", False), is_space=d.get("is_space", False),
            like_num=d.get("like_num", False),
            morph_data=d.get("morph_data"), tag=d.get("tag", ""),
        )

    def __repr__(self) -> str:
        return f"Token({self.text!r}, pos={self.pos}, dep={self.dep})"


class _MorphAnalysis:
    """
    Lightweight morphological analysis wrapper.
    
    Supports the .get(key) method used by encoder heads.
    """
    __slots__ = ('_data',)
    
    def __init__(self, data: Dict[str, List[str]]):
        self._data = data
    
    def get(self, key: str) -> List[str]:
        """Get morphological feature values for a key."""
        return self._data.get(key, [])


@dataclass(frozen=True)
class NounChunk:
    """A noun phrase span extracted from the dependency parse.

    Represents a minimal noun phrase: determiner? + modifiers* + compound* + head noun.
    The root token is the syntactic head of the chunk.
    """
    text: str
    start_token: int        # Start token index
    end_token: int          # End token index (exclusive)
    root_idx: int           # Index of the head noun token
    root_dep: str           # Dependency relation of the head noun
    root_head_idx: int      # Index of the token the head noun attaches to

    def to_dict(self) -> dict:
        return {"text": self.text, "start_token": self.start_token,
                "end_token": self.end_token, "root_idx": self.root_idx,
                "root_dep": self.root_dep, "root_head_idx": self.root_head_idx}

    @classmethod
    def from_dict(cls, d: dict) -> 'NounChunk':
        return cls(text=d["text"], start_token=d["start_token"],
                   end_token=d["end_token"], root_idx=d["root_idx"],
                   root_dep=d["root_dep"], root_head_idx=d["root_head_idx"])


# Dependency labels that mark a token as a noun chunk head.
# Includes "dep" because the rule-based parser uses it as a fallback
# for labels a full dependency parser would assign as attr, pobj, etc.
_NOUN_CHUNK_HEAD_DEPS = frozenset({
    "nsubj", "nsubjpass", "dobj", "pobj", "attr", "appos", "conj",
    "dep", "ROOT",
})
# Pronouns use a narrower set (no "dep" fallback — avoids spurious chunks).
_PRON_CHUNK_HEAD_DEPS = frozenset({
    "nsubj", "nsubjpass", "dobj", "pobj", "attr",
})


def _extract_noun_chunks(tokens: List[Token]) -> List[NounChunk]:
    """Extract noun chunks from a dependency-parsed token list.

    Algorithm (the usual English noun-chunk rules):
    1. Find head nouns: NOUN/PROPN with dep in eligible set, or PRON with
       dep in narrower set.
    2. For each head, walk the dependency subtree leftward to find the
       chunk's left boundary (determiners, compounds, adjective modifiers).
    3. Require the left subtree tokens to form a contiguous span.
    """
    if not tokens:
        return []

    n = len(tokens)

    # Build children map: parent_idx -> [child_idx, ...]
    children_map: Dict[int, List[int]] = {i: [] for i in range(n)}
    for t in tokens:
        if t.head_idx != t.idx and 0 <= t.head_idx < n:
            children_map[t.head_idx].append(t.idx)

    def _left_subtree(root_idx: int) -> List[int]:
        """Collect all descendant indices <= root_idx (left subtree)."""
        result = [root_idx]
        visited = {root_idx}
        stack = list(children_map[root_idx])
        while stack:
            ci = stack.pop()
            if ci <= root_idx and ci not in visited:
                visited.add(ci)
                result.append(ci)
                stack.extend(children_map[ci])
        return result

    chunks: List[NounChunk] = []
    seen: set = set()  # track token indices already in a chunk

    for t in tokens:
        # Skip tokens already consumed by a chunk
        if t.idx in seen:
            continue

        # Check if this token is a valid chunk head
        is_head = False
        if t.pos in ("NOUN", "PROPN") and t.dep in _NOUN_CHUNK_HEAD_DEPS:
            is_head = True
        elif t.pos == "PRON" and t.dep in _PRON_CHUNK_HEAD_DEPS:
            is_head = True

        if not is_head:
            continue

        # Compute left subtree
        left_indices = sorted(_left_subtree(t.idx))

        # Require contiguous span (no gaps)
        if left_indices:
            start = left_indices[0]
            end = t.idx + 1
            # Check contiguity: all indices between start and end must be present
            expected = set(range(start, end))
            actual = set(left_indices)
            if not expected.issubset(actual):
                # Fall back to just the head token if subtree has gaps
                start = t.idx
                end = t.idx + 1
        else:
            start = t.idx
            end = t.idx + 1

        text = " ".join(tokens[i].text for i in range(start, end))
        chunk = NounChunk(
            text=text,
            start_token=start,
            end_token=end,
            root_idx=t.idx,
            root_dep=t.dep,
            root_head_idx=t.head_idx,
        )
        chunks.append(chunk)
        seen.update(range(start, end))

    return chunks


@dataclass(frozen=True)
class Entity:
    """A named entity span."""
    text: str
    label: str              # Entity type (PERSON, ORG, GPE, etc.)
    start_token: int        # Start token index
    end_token: int          # End token index (exclusive)

    def to_dict(self) -> dict:
        return {"text": self.text, "label": self.label,
                "start_token": self.start_token, "end_token": self.end_token}

    @classmethod
    def from_dict(cls, d: dict) -> 'Entity':
        return cls(text=d["text"], label=d["label"],
                   start_token=d["start_token"], end_token=d["end_token"])


@dataclass(frozen=True)
class Sentence:
    """A sentence span."""
    start_token: int        # Start token index
    end_token: int          # End token index (exclusive)
    text: str               # Sentence text

    def to_dict(self) -> dict:
        return {"start_token": self.start_token, "end_token": self.end_token,
                "text": self.text}

    @classmethod
    def from_dict(cls, d: dict) -> 'Sentence':
        return cls(start_token=d["start_token"], end_token=d["end_token"],
                   text=d["text"])


@dataclass
class ParsedDocument:
    """
    Standardized representation of a parsed document.
    
    This class provides a backend-agnostic interface for accessing
    NLP parse results. All NLP backends must produce ParsedDocument
    instances with consistent behavior.
    
    Provides the interface the encoder heads read (iteration, indexing,
    .sents, .ents, .noun_chunks).
    """
    text: str
    tokens: List[Token]
    entities: List[Entity]
    sentences: List[Sentence]
    
    # Optional: store backend-specific data for advanced use cases
    _backend_data: Any = field(default=None, repr=False)

    # The sentence sketch (src/nlp/sketch): NLP1's skeleton, built with the
    # parse (rule backend), and NLP2's resolved sketch once the entity head has
    # run. None when the backend does not build one / NLP2 has not run.
    skeleton: Any = field(default=None, repr=False, compare=False)
    sketch: Any = field(default=None, repr=False, compare=False)
    
    def __post_init__(self):
        """Set up token references (head token, parent document)."""
        # Link each token to its head token and parent document
        for token in self.tokens:
            token._doc = self  # For children property access
            if token.head_idx < len(self.tokens):
                token._head_token = self.tokens[token.head_idx]
    
    def __len__(self) -> int:
        """Number of tokens."""
        return len(self.tokens)
    
    def __getitem__(self, idx):
        """
        Get token by index or slice.
        
        For slices, returns a _Span object with .text property.
        """
        if isinstance(idx, slice):
            return _Span(self, idx.start or 0, idx.stop or len(self.tokens))
        return self.tokens[idx]
    
    def __iter__(self) -> Iterator[Token]:
        """Iterate over tokens."""
        return iter(self.tokens)
    
    def get_token_texts(self) -> List[str]:
        """Get list of token texts."""
        return [t.text for t in self.tokens]
    
    def get_lemmas(self) -> List[str]:
        """Get list of token lemmas."""
        return [t.lemma for t in self.tokens]
    
    def get_sentence_texts(self) -> List[str]:
        """Get list of sentence texts."""
        return [s.text for s in self.sentences]
    
    def tokens_by_pos(self, *pos_tags: str) -> List[Token]:
        """Get tokens with specific POS tags."""
        pos_set = set(pos_tags)
        return [t for t in self.tokens if t.pos in pos_set]
    
    def tokens_by_dep(self, *dep_tags: str) -> List[Token]:
        """Get tokens with specific dependency relations."""
        dep_set = set(dep_tags)
        return [t for t in self.tokens if t.dep in dep_set]
    
    def get_head(self, token: Token) -> Token:
        """Get the syntactic head of a token."""
        return self.tokens[token.head_idx]
    
    def get_children(self, token: Token) -> List[Token]:
        """Get syntactic children of a token."""
        return [t for t in self.tokens if t.head_idx == token.idx and t.idx != token.idx]
    
    def entity_tokens(self, entity: Entity) -> List[Token]:
        """Get tokens belonging to an entity."""
        return self.tokens[entity.start_token:entity.end_token]
    
    def sentence_tokens(self, sentence: Sentence) -> List[Token]:
        """Get tokens belonging to a sentence."""
        return self.tokens[sentence.start_token:sentence.end_token]
    
    @property
    def sents(self) -> Iterator['_SentenceSpan']:
        """
        Iterate over sentences.

        Yields _SentenceSpan objects (.text, .start, .end, token iteration).
        """
        for sent in self.sentences:
            yield _SentenceSpan(self, sent)
    
    @property
    def noun_chunks(self) -> List[NounChunk]:
        """Extract noun chunks from the dependency parse.

        Chunks are cached after first computation.
        """
        if not hasattr(self, '_noun_chunks_cache'):
            object.__setattr__(self, '_noun_chunks_cache',
                               _extract_noun_chunks(self.tokens))
        return self._noun_chunks_cache

    @property
    def ents(self) -> List['_EntitySpan']:
        """
        Get named entities as spans.
        """
        return [_EntitySpan(self, ent) for ent in self.entities]

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "tokens": [t.to_dict() for t in self.tokens],
            "entities": [e.to_dict() for e in self.entities],
            "sentences": [s.to_dict() for s in self.sentences],
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'ParsedDocument':
        return cls(
            text=d["text"],
            tokens=[Token.from_dict(t) for t in d["tokens"]],
            entities=[Entity.from_dict(e) for e in d["entities"]],
            sentences=[Sentence.from_dict(s) for s in d["sentences"]],
        )


# The sketch fields decode from the wire on first read (src/nlp/wire_field.py):
# a stage that only passes a document on never decodes its sketches. Set after
# the dataclass is built, so its __init__ assigns them through the descriptor.
ParsedDocument.skeleton = WireField("skeleton")
ParsedDocument.sketch = WireField("sketch")


class _Span:
    """Span wrapper for slices."""
    __slots__ = ('_doc', '_start', '_end')
    
    def __init__(self, doc: ParsedDocument, start: int, end: int):
        self._doc = doc
        self._start = start
        self._end = min(end, len(doc.tokens))
    
    @property
    def text(self) -> str:
        """Get the text of all tokens in the span."""
        return ' '.join(t.text for t in self._doc.tokens[self._start:self._end])
    
    @property
    def start(self) -> int:
        return self._start
    
    @property
    def end(self) -> int:
        return self._end
    
    def __iter__(self) -> Iterator[Token]:
        return iter(self._doc.tokens[self._start:self._end])
    
    def __len__(self) -> int:
        return self._end - self._start
    
    def __getitem__(self, idx):
        if isinstance(idx, slice):
            new_start = self._start + (idx.start or 0)
            new_end = self._start + (idx.stop or (self._end - self._start))
            return _Span(self._doc, new_start, min(new_end, self._end))
        return self._doc.tokens[self._start + idx]


class _SentenceSpan:
    """Sentence span wrapper."""
    __slots__ = ('_doc', '_sent')

    def __init__(self, doc: ParsedDocument, sent: Sentence):
        self._doc = doc
        self._sent = sent

    @property
    def text(self) -> str:
        return self._sent.text

    @property
    def start(self) -> int:
        return self._sent.start_token

    @property
    def end(self) -> int:
        return self._sent.end_token

    @property
    def ents(self) -> List['_EntitySpan']:
        """Entities within this sentence's token range."""
        s, e = self._sent.start_token, self._sent.end_token
        return [
            _EntitySpan(self._doc, ent)
            for ent in self._doc.entities
            if ent.start_token >= s and ent.end_token <= e
        ]

    def __iter__(self) -> Iterator[Token]:
        return iter(self._doc.tokens[self._sent.start_token:self._sent.end_token])

    def __len__(self) -> int:
        return self._sent.end_token - self._sent.start_token


class _EntitySpan:
    """Entity span wrapper."""
    __slots__ = ('_doc', '_ent')
    
    def __init__(self, doc: ParsedDocument, ent: Entity):
        self._doc = doc
        self._ent = ent
    
    @property
    def text(self) -> str:
        return self._ent.text
    
    @property
    def label_(self) -> str:
        return self._ent.label
    
    @property
    def start(self) -> int:
        return self._ent.start_token
    
    @property
    def end(self) -> int:
        return self._ent.end_token
    
    def __iter__(self) -> Iterator[Token]:
        return iter(self._doc.tokens[self._ent.start_token:self._ent.end_token])
    
    def __len__(self) -> int:
        return self._ent.end_token - self._ent.start_token


class NLPService(ABC):
    """
    Abstract interface for NLP parsing services.
    
    Implementations of this interface provide text parsing; the rule
    backend (backends/rule_backend) is the one NAM runs.
    
    The interface is designed for high-throughput scenarios:
    - parse_batch() should be preferred for multiple texts
    - Implementations may use multiprocessing to avoid GIL
    - Results are returned as standardized ParsedDocument objects
    """
    
    @abstractmethod
    def parse(self, text: str, title: str = "") -> Optional[ParsedDocument]:
        """
        Parse a single text.
        
        Args:
            text: Text to parse
            title: The record title (ingest); a backend that builds the
                sentence sketch's skeleton uses it for the topic candidate.
            
        Returns:
            ParsedDocument or None on error
        """
        pass
    
    @abstractmethod
    def parse_batch(self, texts: List[str]) -> List[Optional[ParsedDocument]]:
        """
        Parse multiple texts efficiently.
        
        This method should be used when parsing multiple texts, as
        implementations may batch operations for better performance.
        
        Args:
            texts: List of texts to parse
            
        Returns:
            List of ParsedDocument objects (or None for failures)
        """
        pass
    
    @abstractmethod
    def start(self) -> None:
        """
        Start the NLP service.
        
        This may involve loading models, starting worker processes, etc.
        Some implementations may start automatically on first use.
        """
        pass
    
    @abstractmethod
    def stop(self) -> None:
        """
        Stop the NLP service and release resources.
        
        This should clean up any background processes, connections, etc.
        """
        pass
    
    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Check if the service is running and ready to accept requests."""
        pass
    
    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Name of the NLP backend (e.g. 'rule')."""
        pass
    
    def get_metrics(self) -> Dict:
        """Return observable metrics. Override in subclass for richer data."""
        return {
            "head_type": "nlp",
            "backend": self.backend_name,
            "running": self.is_running,
        }

    def config_summary(self) -> Dict:
        """Return key config params. Override in subclass."""
        return {"backend": self.backend_name}

    def __enter__(self):
        """Context manager support."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager support."""
        self.stop()
        return False
