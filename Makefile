.PHONY: help test test-blis lint fmt generate-language-data diff-test diff-test-model diff-test-sv diff-test-sv-tokenizer diff-test-ops bootstrap-ref download-assets download-assets-sv build clean

help:
	@echo "gospacy — make targets:"
	@echo "  bootstrap-ref     create Python ref venv and install requirements-ref.txt"
	@echo "  download-assets   fetch reference model and corpora into testdata/"
	@echo "  download-assets-sv fetch checksum-pinned Swedish sm/md/lg models + corpus"
	@echo "  generate-language-data regenerate pinned English/Swedish language tables"
	@echo "  diff-test         regenerate ALL golden fixtures (pipeline + ops + murmur)"
	@echo "  diff-test-sv      regenerate Swedish tokenizer + sm/md/lg pipeline goldens"
	@echo "  diff-test-ops     regenerate ops + murmur golden fixtures only"
	@echo "  test              go test ./... (pure-Go default)"
	@echo "  test-blis         go test -tags blis ./..."
	@echo "  lint              golangci-lint run"
	@echo "  fmt               gofmt -s -w ."
	@echo "  build             go build ./..."
	@echo "  clean             remove generated artefacts"

test:
	go test ./...

test-blis:
	go test -tags blis ./...

lint:
	golangci-lint run

fmt:
	gofmt -s -w .
	go vet ./...

build:
	go build ./...

generate-language-data:
	go run ./internal/cmd/genexceptions
	go run ./internal/cmd/genexceptions -lang sv
	go run ./internal/cmd/genstopwords
	go run ./internal/cmd/genstopwords -lang sv
	go run ./internal/cmd/genpunctuation -lang sv

bootstrap-ref:
	bash testharness/bootstrap.sh

download-assets:
	bash testharness/download_assets.sh

download-assets-sv:
	bash testharness/download_assets_sv.sh "$${GOSPACY_MODEL:-all}"

diff-test:
	testharness/.venv/bin/python testharness/dump_all.py
	testharness/.venv/bin/python testharness/dump_ops.py all
	testharness/.venv/bin/python testharness/dump_murmur.py
	testharness/.venv/bin/python testharness/dump_stringstore.py
	testharness/.venv/bin/python testharness/dump_lex_attrs.py
	testharness/.venv/bin/python testharness/dump_tokenizer.py
	testharness/.venv/bin/python testharness/dump_bundle.py
	testharness/.venv/bin/python testharness/dump_tagger.py
	testharness/.venv/bin/python testharness/dump_attribute_ruler.py
	testharness/.venv/bin/python testharness/dump_lemmatizer.py

# Regenerate the small, exact end-to-end fixtures for one model selected by
# GOSPACY_MODEL. The default remains en_core_web_sm for backward compatibility.
diff-test-model:
	testharness/.venv/bin/python testharness/dump_bundle.py
	testharness/.venv/bin/python testharness/dump_pipeline.py
	testharness/.venv/bin/python testharness/dump_tagger.py
	testharness/.venv/bin/python testharness/dump_morphologizer.py
	testharness/.venv/bin/python testharness/dump_attribute_ruler.py
	testharness/.venv/bin/python testharness/dump_lemmatizer.py
	testharness/.venv/bin/python testharness/dump_arcs_cases.py
	testharness/.venv/bin/python testharness/dump_entities_cases.py
	testharness/.venv/bin/python testharness/dump_static_vectors.py

diff-test-sv-tokenizer:
	GOSPACY_MODEL=sv_core_news_sm testharness/.venv/bin/python testharness/dump_tokenizer.py
	testharness/.venv/bin/python testharness/dump_sv_lex_attrs.py
	testharness/.venv/bin/python testharness/build_tokenizer_corpus_sv.py
	testharness/.venv/bin/python testharness/dump_tokenizer_corpus_sv.py

diff-test-sv: diff-test-sv-tokenizer
	GOSPACY_MODEL=sv_core_news_sm $(MAKE) diff-test-model
	GOSPACY_MODEL=sv_core_news_md $(MAKE) diff-test-model
	GOSPACY_MODEL=sv_core_news_lg $(MAKE) diff-test-model

diff-test-ops:
	testharness/.venv/bin/python testharness/dump_ops.py all
	testharness/.venv/bin/python testharness/dump_murmur.py

clean:
	rm -rf testdata/models testdata/corpora
	rm -rf testharness/.venv
	rm -rf coverage.txt dist/
