# Swedish test asset attribution

The Swedish model bundles are downloaded for differential testing and are not
stored in this repository. They are official Explosion spaCy model releases,
version 3.8.0, authored by Explosion and distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/):

| Bundle | Release | SHA-256 of source tarball |
|---|---|---|
| `sv_core_news_sm` | [3.8.0](https://github.com/explosion/spacy-models/releases/tag/sv_core_news_sm-3.8.0) | `027c2f594b23d4f6f51080c462cc22fa986091fd32bea102b04ee3639f313dec` |
| `sv_core_news_md` | [3.8.0](https://github.com/explosion/spacy-models/releases/tag/sv_core_news_md-3.8.0) | `57e20b2c301bfd18805ae95da728f69c6e510b77ebb5fc07826e970abf9c30cd` |
| `sv_core_news_lg` | [3.8.0](https://github.com/explosion/spacy-models/releases/tag/sv_core_news_lg-3.8.0) | `82a4b3d96e643f9d5c559536a7d6e500a35504aaf84d31b42cc415bbd3f4e788` |

The downloader also pins a digest of each extracted file tree. Restored CI
caches are accepted only when their current contents match that digest.

The committed Swedish pipeline, tagger, morphologizer, lemmatizer, parser,
entity, and bundle-metadata JSON fixtures are small reference outputs derived
from those models. They retain this attribution and are made available under
CC BY-SA 4.0. The repository's Go and Python source code remains under the
project MIT license.

The optional Swedish tokenizer corpus is built locally from
[UD Swedish Talbanken](https://github.com/UniversalDependencies/UD_Swedish-Talbanken)
release `r2.15`, pinned to commit
`a409eb7dda6817b4a566bc947709850fcef3381c`. The corpus and generated
full-corpus golden are gitignored; the upstream treebank's `LICENSE.txt` and
attribution govern that material.
