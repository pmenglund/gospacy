# Example: load-spacy-bundle

Loads a supported English or Swedish `.spacy` model directory and prints its
language, configured pipeline, token annotations, and per-pipe status.

## Running

Download a model (one-time, via the testharness):

```bash
make bootstrap-ref
make download-assets
# Or: make download-assets-sv
```

Then build and run:

```bash
go run ./examples/load-spacy-bundle ./testdata/models/en_core_web_sm

go run ./examples/load-spacy-bundle ./testdata/models/sv_core_news_sm \
  'Svenska är ett nordiskt språk.'
```

Expected output (excerpt):

```
Language: en
Pipeline: [tok2vec tagger parser attribute_ruler lemmatizer ner]

Pipe("Hello world. Don't go to the U.S.A. today!"):
  IDX  TEXT            TAG    POS    MORPH                     LEMMA        HEAD DEP
  0    Hello           UH     INTJ                             hello        2    intj
  1    world           NN     NOUN   Number=Sing               world        0    npadvmod
  2    .               .      PUNCT  PunctType=Peri            .            0    punct
  ...
```

For the Swedish bundles, the active pipeline is tok2vec, tagger,
morphologizer, parser, trainable lemmatizer, attribute ruler, and NER. Only
`senter` is normally skipped because the official config lists it in
`nlp.disabled`.

## What this demonstrates

- gospacy reads a Python-trained `.spacy` bundle from disk without Python at
  runtime.
- Tokenization, offsets, Tag, POS, Morph, Lemma, Head, Dep, SentStart, EntIOB,
  and EntType are checked against exact Python fixtures for every supported
  model size.
- The Swedish trainable edit-tree lemmatizer and morphologizer load from the
  official serialized component data.
- Disabled `senter` remains skipped; the parser supplies sentence boundaries.
