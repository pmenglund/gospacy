# gospacy

A Go port of [Explosion's spaCy](https://github.com/explosion/spaCy), inference only.

**Status:** Alpha. Pure-Go CPU inference supports the official spaCy 3.8.0
English `en_core_web_{sm,md,lg}` and Swedish `sv_core_news_{sm,md,lg}`
bundles against pinned spaCy 3.8.14. See [Limitations](#limitations) below.

**Goal:** `go get` a Go library that loads `.spacy` model bundles trained in Python and runs the inference pipeline with no Python runtime required.

---

## Quickstart

```bash
go get github.com/bioshock/gospacy/v3@v3.8.14-port.0
```

```go
package main

import (
    "fmt"

    "github.com/bioshock/gospacy/v3/bundle"
)

func main() {
    b, err := bundle.FromDisk("./en_core_web_sm")
    if err != nil {
        panic(err)
    }
    doc, err := b.Pipe("Don't go to the U.S.A. today.")
    if err != nil {
        panic(err)
    }
    ss := b.Vocab.StringStore()
    for i := 0; i < doc.NumTokens(); i++ {
        tok := doc.Tokens[i]
        tag, _ := ss.Lookup(tok.Tag)
        pos, _ := ss.Lookup(tok.POS)
        dep, _ := ss.Lookup(tok.Dep)
        fmt.Printf("%-10s %-6s %-6s head=%-2d %s\n", tok.Text, tag, pos, tok.Head, dep)
    }
}
```

Get the model: download `en_core_web_sm-3.8.0.tar.gz` from
[github.com/explosion/spacy-models](https://github.com/explosion/spacy-models/releases?q=en_core_web_sm)
and extract it. The directory you pass to `bundle.FromDisk` is the one
containing `meta.json` and `config.cfg`.

For Swedish, the repository can fetch and checksum-verify all three supported
bundles:

```bash
make bootstrap-ref
make download-assets-sv
go run ./examples/load-spacy-bundle ./testdata/models/sv_core_news_sm \
  'Svenska är ett nordiskt språk.'
```

---

## Supported models

Six official spaCy 3.8.0 bundles are supported. The English regression
fixtures keep their original filenames; Swedish goldens use `_sv`, `_sv_md`,
and `_sv_lg` suffixes.

| Model | Version | Components |
|---|---|---|
| `en_core_web_sm` | 3.8.0 | tok2vec (`Tok2Vec.v2` / `MultiHashEmbed.v2` / `MaxoutWindowEncoder.v2`), tagger (`Tagger.v2`), parser (`TransitionBasedParser.v2` / `TransitionModel.v1` / `PrecomputableAffine.v1`), attribute_ruler, lemmatizer (rule + lookup modes) |
| `en_core_web_md` | 3.8.0 | All sm architectures + `StaticVectors.v2` 7th-arm in `MultiHashEmbed.v2` (vocab/vectors 20000×300, key2row 684830 entries) |
| `en_core_web_lg` | 3.8.0 | Same architecture as md, larger vector table (vocab/vectors 342918×300, same key2row) |
| `sv_core_news_sm` | 3.8.0 | Swedish tokenizer/vocabulary, tagger, morphologizer, parser, trainable edit-tree lemmatizer, attribute ruler, NER |
| `sv_core_news_md` | 3.8.0 | All Swedish sm components + Floret subword vectors (50000×300) |
| `sv_core_news_lg` | 3.8.0 | Same component architecture as Swedish md, with a 200000×300 Floret table |

Transformer bundles and languages other than English and Swedish remain out of
scope — see [`NOT_YET_PORTED.md`](NOT_YET_PORTED.md).

---

## Compatibility against Python spaCy 3.8.14

English was measured end-to-end on 8 fixture sentences (68 tokens) from
`testharness/pipeline_cases.json`:

| Attribute | Match | Target ([OVERVIEW §5](OVERVIEW.md#5-compatibility-goals)) |
|---|---|---|
| Tag (fine-grained POS) | 68/68 (100%) | ≥99% pure-Go |
| POS (coarse Universal) | 68/68 (100%) | ≥99% pure-Go |
| Morphology | 68/68 (100%) | — (not in §5 table) |
| Lemma | 68/68 (100%) | — (not in §5 table) |
| Head (UAS) | 68/68 (100%) | ≥97% pure-Go |
| Dep label | 68/68 (100%) | ≥97% pure-Go |

These are the numbers from [`CHANGELOG.md`](CHANGELOG.md) v0.0.5-alpha. We
exceed every §5 target. If you observe a divergence on a larger corpus, please
file an issue; the runtime KNOWN_DIVERGENCES list is currently empty.

Swedish uses the fixed corpus in `testharness/pipeline_cases_sv.json`. For each
of sm, md, and lg, the committed `pipeline_sv*.json` fixture covers token text,
rune offsets, Tag, POS, Morph, Lemma, Head, Dep, SentStart, EntIOB, and EntType.
The Go tests require exact equality with Python for every field. The separate
UD Swedish Talbanken tokenizer differential requires at least 99.99% sentence
agreement and currently matches 6,026/6,026 sentences (100%).

---

## Building

```bash
make build           # pure-Go default (no system deps)
make test            # pure-Go tests (~16 packages)
make test-blis       # cgo+BLIS tests — see Build flags below
```

### Build flags

- **Default (no tag):** pure-Go. Uses `gonum.org/v1/gonum` for gemm. No system
  dependencies. This is what `go get` produces.
- **`-tags blis`:** routes hot ops through a cgo wrapper around
  [libblis](https://github.com/flame/blis). Currently a scaffold — the cgo
  bindings are stubs. Not exercised by v0.1 differential tests. See
  [`NOT_YET_PORTED.md`](NOT_YET_PORTED.md#full-cgo--blis-bindings).

---

## Verifying against Python

```bash
make bootstrap-ref      # one-time: create Python ref venv
make download-assets    # one-time: fetch reference model and corpora
make diff-test          # regenerate golden fixtures from Python
make test               # Go tests load goldens and compare

make download-assets-sv # checksum-pinned Swedish sm/md/lg + Talbanken corpus
make diff-test-sv       # Swedish tokenizer + exact sm/md/lg annotations
```

The pinned reference environment uses Python 3.12–3.13. If the default
`python3` is newer, run
`PYTHON=/path/to/python3.12 make bootstrap-ref`.

---

## Examples

- [`examples/tokenize/`](examples/tokenize/) — smallest possible demo:
  English tokenizer only, no bundle.
- [`examples/load-spacy-bundle/`](examples/load-spacy-bundle/) — load a bundle
  in either supported language and run its configured pipeline. Prints
  text/tag/pos/morph/lemma/head/dep.
- [`examples/load-thinc-model/`](examples/load-thinc-model/) — load a Python-trained
  thinc Chain model and run forward without any of the spaCy pipeline.
- [`examples/bench/`](examples/bench/) — throughput smoke test
  (sentences/sec, tokens/sec) on 100 short sentences.

---

## Project layout

```
nn/                — Ops + Model tree + layers + msgpack loader (the thinc port)
vocab/             — StringStore + Lexeme + Vocab + Vectors
tokenizer/         — Rule-based tokenizer (regexp2)
lang/en/           — English tokenizer rules and exceptions
lang/sv/           — Swedish tokenizer rules, exceptions, and lexical data
config/            — config.cfg parser (INI-ish)
registry/          — 22 spaCy architecture factories
bundle/            — .spacy bundle reader (FromDisk + Pipe)
doc/               — Doc / Token / Span runtime types
pipeline/          — Tagger / Parser / AttributeRuler / Lemmatizer
internal/lookups/  — msgpack lookup table loader
testharness/       — Python ref scripts that produce goldens
```

See [`OVERVIEW.md`](OVERVIEW.md) for the full architecture document, the
upstream-pinning model, and the project roadmap.

---

## Versioning

Releases follow `vX.Y.Z-port.N` where `X.Y.Z` is the pinned upstream spaCy
version. `v3.8.14-port.0` ports spaCy 3.8.14, first iteration of our port. See
the [`UPSTREAM`](UPSTREAM) file at repo root for the pinned commit and
[OVERVIEW §3](OVERVIEW.md#3-versioning-model) for the full model.

---

## Limitations

gospacy is intentionally narrow. The following are explicitly out of scope
and have a one-line rationale in [`NOT_YET_PORTED.md`](NOT_YET_PORTED.md):

- **Entity Linker.** Downstream of NER (which is ported in v0.2); no anchor demand yet.
- **Training, oracle, gradients.** Inference only.
- **Beam search.** Greedy decoding only (`beam_width=1`).
- **`senter`.** Disabled by default in the supported official English and
  Swedish bundles; sentence boundaries come from the parser.
- **Languages other than English and Swedish.** Unsupported `nlp.lang` values
  return an explicit load error.
- **GPU.** CPU only.
- **Full cgo+BLIS.** Scaffold exists; bindings deferred (pure-Go is already
  2.2× faster than Python end-to-end as of v0.2).
- **Custom user pipeline components.** Known built-in components execute in
  configured `nlp.pipeline` order, but user-registered Python components are
  not available in Go.

Runtime divergences from Python (when any exist) are tracked in
[`KNOWN_DIVERGENCES.md`](KNOWN_DIVERGENCES.md). The list is currently empty.

---

## License

Source code is MIT — see [`LICENSE`](LICENSE). The downloaded Swedish model
bundles and Swedish golden outputs are CC BY-SA 4.0; see
[`testdata/ATTRIBUTION.md`](testdata/ATTRIBUTION.md) for attribution and exact
checksums.
