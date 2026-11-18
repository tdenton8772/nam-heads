"""The sentence sketch's data model.

Two products, one per pass, each stamped with its stage contract
(the stage contracts a slot declares):

* ``Skeleton`` -- NLP1 (``skeleton.build_skeleton``), from the parse and the
  record title alone: logical sentences, mention CANDIDATES, clauses whose
  slots are token spans, the per-sentence cue summary the ontology head reads,
  and the title-matched topic candidate. Contract ``sketch-skeleton-v1``.
* ``Sketch`` -- NLP2 (``resolve.resolve_sketch``), the skeleton resolved
  against the entity head's entities: actor chains, every mention placed in a
  chain (or left unresolved, chain -1), every participant slot, modifier and
  adjunct carrying the chains that fill it. Contract ``sketch-resolved-v1``.

Every position is a token index into the parsed document (``end`` exclusive).
Ids are list positions (mention i is ``mentions[i]``, chain c is
``chains[c]``, clause k is ``clauses[k]``); -1 means none. The ``doc`` field of
either product is an in-process back reference to the parsed document, never
serialized and never compared.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from .wire_field import WireField

SKELETON_CONTRACT = "sketch-skeleton-v1"
RESOLVED_CONTRACT = "sketch-resolved-v1"

# Mention kinds. ``implicit`` is the unwritten subject of a fronted participle
# ("Founded in 1847, the city ..."): a zero-width mention at the participle,
# whose ``ref`` is the main subject's mention.
MENTION_KINDS = ("name", "short", "pronoun", "description", "appositive", "implicit")

CLAUSE_TYPES = ("copular", "transitive", "intransitive", "passive", "existential",
                "list", "fragment")

# How a clause relates to its ``parent`` clause. ``complement``: an infinitive
# or gerund the parent's verb governs ("aimed to provide", "began playing");
# ``participle``: a fronted or trailing participle clause sharing the parent's
# subject.
CLAUSE_LINKS = ("main", "coordinate", "subordinate", "complement", "relative", "participle")

ADJUNCT_ROLES = ("time", "place", "manner", "cause", "purpose", "instrument")

MODIFIER_KINDS = ("amod", "compound", "nummod", "poss", "appos", "nmod")

SLOTS = ("actor", "patient", "recipient", "complement")


@dataclass(slots=True)
class Mention:
    start: int
    end: int
    head: int
    kind: str
    # NLP1: the structural antecedent the kind was read from -- the long form
    # of a short name, the phrase an appositive renames, the main subject of a
    # fronted participle -- else -1. NLP2 keeps it.
    ref: int = -1
    chain: int = -1


@dataclass(slots=True)
class Chain:
    chain_id: int
    canonical: str            # the entity head's surface, else the longest name mention
    label: str                # NER label of the canonical mention ("" when none)
    is_topic: bool
    mentions: List[int]       # mention ids, text order
    entity: str = ""          # the entity head's id for the chain's entity
    aliases: List[str] = field(default_factory=list)  # other entity ids folded in (short forms)


@dataclass(slots=True)
class Arg:
    """A participant slot's filler: a phrase (``start``/``end``, its head
    token) and the head of each conjunct ("Illinois and Utah" -> two heads).
    ``implicit``: the filler is not written in the clause but shared with
    another one (a relative clause's antecedent, a participle's or a
    coordinate verb's subject) and the span is where it is written."""
    start: int
    end: int
    head: int
    heads: Tuple[int, ...] = ()
    implicit: bool = False
    chains: Tuple[int, ...] = ()   # NLP2: the chain of each conjunct head that has one


@dataclass(slots=True)
class Action:
    lemma: str                # repaired verb base ("became" -> "become"); "be" for a copula
    particle: str = ""        # a particle that changes the meaning ("know" + "as")
    voice: str = "active"     # "active" | "passive"
    tense: str = ""           # "past" | "present" | "future" | "" (non-finite or modal)
    negated: bool = False
    modal: str = ""           # can, could, may, might, must, shall, should, will, would
    token: int = -1           # the head verb (or copula) token
    start: int = -1           # the verb group: auxiliaries .. head [particle]
    end: int = -1


@dataclass(slots=True)
class Modifier:
    slot: str                 # actor | patient | recipient | complement
    start: int
    end: int
    kind: str                 # amod | compound | nummod | poss | appos | nmod
    chains: Tuple[int, ...] = ()


@dataclass(slots=True)
class Adjunct:
    role: str                 # time | place | manner | cause | purpose | instrument
    start: int
    end: int
    head: int
    marker: str = ""          # the preposition / subordinator, lower case ("" when none)
    chains: Tuple[int, ...] = ()


@dataclass(slots=True)
class Clause:
    sentence: int             # logical sentence index (``sentences``)
    start: int
    end: int
    type: str
    template: str
    link: str = "main"
    parent: int = -1          # the clause ``link`` relates this one to
    action: Optional[Action] = None
    actor: Optional[Arg] = None
    patient: Optional[Arg] = None
    recipient: Optional[Arg] = None
    complement: Optional[Arg] = None
    modifiers: List[Modifier] = field(default_factory=list)
    adjuncts: List[Adjunct] = field(default_factory=list)

    def slot(self, name: str) -> Optional[Arg]:
        return getattr(self, name)


@dataclass(slots=True)
class SentenceSummary:
    """The weighted cue vector of one logical sentence (cue key, weight), in
    the key space of ``nam_heads/impls/ontology/codebook/features.py``."""
    cues: List[Tuple[str, float]] = field(default_factory=list)


@dataclass
class Skeleton:
    """NLP1's output (contract ``sketch-skeleton-v1``)."""
    sentences: List[Tuple[int, int]] = field(default_factory=list)
    mentions: List[Mention] = field(default_factory=list)
    clauses: List[Clause] = field(default_factory=list)
    summaries: List[SentenceSummary] = field(default_factory=list)
    topic_mention: int = -1   # the title-matched topic candidate
    title_tokens: int = 0     # leading tokens that are the ingest "<title>. " prefix
    contract: str = SKELETON_CONTRACT
    doc: Any = field(default=None, repr=False, compare=False)

    @classmethod
    def empty(cls) -> "Skeleton":
        """What a reader gets from a message written before the sketch existed."""
        return cls(contract="")

    @property
    def is_empty(self) -> bool:
        return not self.contract


@dataclass
class Sketch:
    """NLP2's output (contract ``sketch-resolved-v1``)."""
    sentences: List[Tuple[int, int]] = field(default_factory=list)
    mentions: List[Mention] = field(default_factory=list)
    chains: List[Chain] = field(default_factory=list)
    clauses: List[Clause] = field(default_factory=list)
    topic: int = -1           # the topic chain
    title_tokens: int = 0
    contract: str = RESOLVED_CONTRACT
    doc: Any = field(default=None, repr=False, compare=False)

    @classmethod
    def empty(cls) -> "Sketch":
        return cls(contract="")

    @property
    def is_empty(self) -> bool:
        return not self.contract

    def chain_of(self, mention: int) -> Optional[Chain]:
        if 0 <= mention < len(self.mentions):
            c = self.mentions[mention].chain
            if 0 <= c < len(self.chains):
                return self.chains[c]
        return None

    def clauses_of(self, chain: int, slots: Tuple[str, ...] = SLOTS) -> List[Tuple[int, str]]:
        """(clause id, slot) for every slot the chain fills, in clause order."""
        out = []
        for k, cl in enumerate(self.clauses):
            for s in slots:
                a = getattr(cl, s)
                if a is not None and chain in a.chains:
                    out.append((k, s))
        return out


# A Sketch read off the wire decodes each part when it is first read
# (src/nlp/wire_field.py; converters._proto_to_sketch): a reader pays only for
# the parts it uses. Set after the dataclass is built, so its __init__ assigns
# them through the descriptors.
for _part in ("sentences", "mentions", "chains", "clauses"):
    setattr(Sketch, _part, WireField(_part))
del _part


def as_tuple(obj: Any) -> Any:
    """A canonical, comparable view of a skeleton or sketch (and its parts):
    plain tuples and scalars, the ``doc`` back reference left out. Used by the
    determinism tests and the wire tests."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple)):
        return tuple(as_tuple(x) for x in obj)
    names = getattr(obj, "__dataclass_fields__", None)
    if names is not None:
        return (type(obj).__name__,) + tuple(
            (n, as_tuple(getattr(obj, n))) for n in names if n != "doc")
    raise TypeError(f"not a sketch value: {type(obj).__name__}")
