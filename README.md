# nam-heads

Pluggable head implementations for NAM, and the SDK they are written against.

NAM gives every record an address. Each dimension of that address is a **slot**
(`ontology`, `entity`, `attribute`, `affordance`, `context`, plus any slot added
later), and a **head** fills a slot; the NLP parser that every head reads is
loaded the same way (slot `nlp`). One implementation is selected per slot, and
an operator can swap the selection on a running cluster without rebuilding
anything. Every implementation NAM runs lives here, its defaults included; NAM
itself is the host: a factory that loads heads, plus the pipeline around them.

| Implementation | What it does |
|---|---|
| `nlp.rule` | NAM's rule parser (the default): tokenizer, POS tagger, lemmatizer, NER and dependency parser, plus the sentence sketch. Contract `parser-v1`. |
| `ontology.codebook` | The default ontology head. A trained codebook over sentence cues from the host's parse picks a BFO 2020 / CCO v2.2 class. It backs off to an ancestor class, or abstains to `bfo:entity`. |
| `ontology.abstain` | The control. It types every record `bfo:entity`, which shows what the ontology head contributes. |
| `ontology.gaius` | Inspired by [gaius](https://github.com/zndx/gaius): ColBERT MaxSim of the record against verbalized BFO/CCO classes. It is not a reproduction (see its README). |
| `ontology.gaius_ref` | gaius's TBox typing, reproduced. It uses the 905 SDG classes that gaius's own loaders read, scores with ColBERT-Zero MaxSim, and matches gaius's top 8 on 34 of 34 test inputs. |
| `entity.default` | Entity resolution: mentions to canonical entity ids, with comparators and a session-backed entity store. |
| `attribute.default` | Attributes from the parse (adjectives, predications), coded by its own CharCNN axis encoder. |
| `affordance.default` | Verbs and their senses, coded from a verb sense table; records with an unknown verb are parked for its learner part, which decides them offline on a GPU. |
| `context.default` | Particular context: dates, places, institutions and fields (its extractor is `context_axis/`). |

## Layout

```
src/nam_heads/
  sdk/                     the contract
    head.py                EncoderHead, EncodingResult, SemanticAddress
    impl_meta.py           IMPL_META: read, checked, discovered (entry points)
    exports.py             what host stages may read from an implementation besides the head (IMPL_META provides)
    host.py                what a head borrows from the host: parser, axis encoder, CPU budget, stores,
                           and the exports of the implementations the host selects
    parse.py               the parse a head reads (ParsedDocument, tokens, sentences, entities)
    sketch_model.py        the sentence sketch's data model (skeleton and resolved sketch)
    wire_field.py          fields decoded from the wire on first read
    store.py, merge.py     head stores: state a head keeps between records, and their merges
    learner.py             head learning: parking a record, and the learner part that decides its values
    sentence_ontology.py   how the host derives per-sentence classes
    testing.py             conformance checks for any implementation
  ontology/                the class registry: BFO 2020 + CCO v2.2 (classes.json),
                           plus an extension for an implementation's own classes
    package.py             plugin packages: pack, verify, unpack (the `nam-heads` command)
    parser.py              the NLP plugin contract (parser-v1)
  impls/<slot>/<name>/     one package per implementation: head.py, its data and models, tests/, tools/
tests/                     conformance over every installed implementation
```

## Setup

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"          # numpy, onnxruntime, tokenizers, scipy, pytest
pytest
```

Without NAM, the tests that need NAM, or the model files, skip:

- **Models.** The MaxSim heads load ONNX exports that are not in this repo.
  Each head's README says how to export one; point to them with
  `NAM_GAIUS_MODEL_DIR` (gaius) or `NAM_GAIUS_REF_MODEL_DIR` (gaius_ref). Set
  `NAM_GAIUS_CACHE_DIR` to keep the class bank between runs.
- **NAM as the host.** Heads never parse: the host passes its parse in
  `context["spacy_doc"]`. The default heads (`nlp.rule` and the entity,
  attribute, affordance and context defaults) keep their state through the
  host's session store (`host.session_kv()`; a host registers it with
  `set_session_kv_factory`, and without one the "kv" store backend is refused),
  and use the method library `nam_core` (record parsing, the sentence sketch,
  the axis encoder, the stores' caches), which is not public. Their packages
  import where `nam_core` is installed; their tests skip without it. A node
  cache in front of the session store (`NAM_<SLOT>_LMDB_PATH`) is NAM's. With
  NAM checked out next to this repo, everything runs:
  `NAM_SRC=../nam-0.0.1/nam pytest`.
- **A head's files.** A head opens its data and model files through
  `host.head_file(path)`, never by its package path alone. A host that keeps the
  heads' files apart from their code (`host.set_models_root(dir)`) serves
  `<dir>/<slot>.<name>@<version>/<the same relative path>` when that directory
  is complete (it holds `model.json`); otherwise the path is the package's own.
  A head's files are its package less code, docs and tests
  (`nam_heads.sdk.package.head_data_files`). A new head should do the same: a
  copy of its code alone, with its files served, must give the same output.

## Plugin packages

A head ships as one versioned package (`.nhp`): its directory, the sha256 of every
file, its `IMPL_META` as data, and its own dependencies as wheels.

```bash
nam-heads pack src/nam_heads/impls/affordance/default -o build/    # one implementation
nam-heads pack-all -o build/                                        # every implementation here
nam-heads verify build/affordance.default-1.0.3.nhp
```

A head's version is the one its `IMPL_META` declares; NAM's head-slot manifest
names the exact version each slot runs. A package is installed into a running
cluster with `POST /v1/admin/plugins` (the raw archive), and runs once a slot
selects it. A new version that writes the same `output` swaps in without
re-ingesting; a different `output` needs re-ingestion.

A version names one code. `versions.lock.json` records each implementation
version's content digest (what `pack` puts under `pkg/`), and the tests fail
when a head's files change while its version stays the same. To change a head,
bump its `IMPL_META` version, then record it:

```bash
nam-heads lock            # adds new versions; never rewrites a recorded one
nam-heads lock --check    # exit 1 if a version's code changed
```

## Exports

Some of NAM's own stages use data that belongs to a head: the bundler folds
verbs with the affordance head's synonyms and admits attributes by the attribute
head's rules, query normalizes entity names the way the entity head does, and the
supervisor writes each head's seed into its store. NAM never imports a head's
modules by name for this. Each contract lists the exports a host may read
(`nam_heads.sdk.exports.CONTRACT_EXPORTS`, with what the host does without
each one), and an implementation declares the ones it provides, and where:

```python
IMPL_META = {..., "provides": {
    "verb_synonyms": "definitions:VERB_SYNONYMS",   # <module in the package>:<attribute>
    "seed": "exports:seed",
}}
```

The declaration is checked when the head is packed (a name the contract does not
list, a missing module or attribute fails the pack) and travels with the package
into NAM's plugin registry, which lists every installed plugin's exports. NAM
reads an export by name from the implementation the head-slot manifest selects;
every export is optional. `testing.check_provides(impl)` imports each declared
export and checks its kind.

## How NAM uses this package

With heads as plugins, NAM loads each selected implementation from its package
(installed as above) into a head host in each ingest pod and into the query
service, one worker process per head, with the CPU the slot is given. NAM also
installs this package at a pinned tag: the SDK and the BFO/CCO registry are the
contract, and its `nam.heads` entry points are what a NAM without plugins runs
(the defaults are its built-ins). Selecting an implementation swaps it into the
ingest workers and the query service between batches. An implementation runs
only while its slot selects it.

To ship a change: tag a release here, then bump the pin in NAM. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to write a new implementation.

## License

Apache-2.0. Third-party data (BFO, CCO, the SDG ontology, Wikipedia probe
texts) is listed in [NOTICE](NOTICE).
