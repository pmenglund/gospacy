package vocab

import (
	"fmt"
	"strings"

	"github.com/bioshock/gospacy/v3/internal/lexflags"
)

// Vocab owns the StringStore and caches one Lexeme per orth hash. Mirrors
// spacy.Vocab — the container shared across every Doc/Token in a pipeline.
//
// Not safe for concurrent use. Get is a lazy-write under the hood: it
// inserts a new Lexeme into the unsynchronized lexemes map on cache miss
// and (via NewLexeme) interns five strings into the StringStore. Callers
// that need parallelism must hold one *Vocab per goroutine; for the
// pipeline-level constraint see bundle.Bundle.Pipe's godoc.
type Vocab struct {
	language string
	strings  *StringStore
	lexemes  map[uint64]*Lexeme
	vectors  *Vectors
}

// NewVocab returns an empty English Vocab. It is equivalent to a successful
// NewVocabForLanguage("en") call and preserves the original constructor's
// signature for existing callers.
func NewVocab() *Vocab {
	v, _ := NewVocabForLanguage("en")
	return v
}

// NewVocabForLanguage returns an empty Vocab configured with the lexical
// attributes and stop-word list for lang. Only languages with complete
// runtime support are accepted.
func NewVocabForLanguage(lang string) (*Vocab, error) {
	switch lang {
	case "en", "sv":
	default:
		return nil, fmt.Errorf("vocab.NewVocabForLanguage: unsupported language %q", lang)
	}
	return &Vocab{
		language: lang,
		strings:  NewStringStore(),
		lexemes:  make(map[uint64]*Lexeme),
	}, nil
}

// Clone returns a deep copy of the Vocab for a parallel-worker handoff. The
// returned Vocab has its own StringStore (deep-copied) and its own lexemes
// map; the source and clone can independently lazy-intern new strings without
// racing. The Vectors pointer is shared by reference because *Vectors is
// immutable post-load (LoadVectorsDir is the only mutator and runs at
// FromDisk time).
//
// Used by bundle.Bundle.Clone for the goroutine-per-Bundle parallelism
// pattern. Safe to call once before launching workers; NOT safe to call
// concurrently with Get on the source Vocab.
func (v *Vocab) Clone() *Vocab {
	dst := &Vocab{
		language: v.language,
		strings:  v.strings.Clone(),
		lexemes:  make(map[uint64]*Lexeme, len(v.lexemes)),
		vectors:  v.vectors,
	}
	for k, lex := range v.lexemes {
		if lex == nil {
			dst.lexemes[k] = nil
			continue
		}
		lexemeCopy := *lex
		dst.lexemes[k] = &lexemeCopy
	}
	return dst
}

// Language returns the ISO language code used for lexical attributes.
func (v *Vocab) Language() string {
	if v == nil {
		return ""
	}
	return v.language
}

// IsStop reports whether text is a stop word in the Vocab's language.
// Matching is Unicode case-insensitive through strings.ToLower.
func (v *Vocab) IsStop(text string) bool {
	if v == nil {
		return false
	}
	lower := strings.ToLower(text)
	switch v.language {
	case "en":
		return IsStopEN(lower)
	case "sv":
		return IsStopSV(lower)
	default:
		return false
	}
}

// LikeNum reports whether text has the language-specific LIKE_NUM lexical
// attribute.
func (v *Vocab) LikeNum(text string) bool {
	if v == nil {
		return false
	}
	switch v.language {
	case "en":
		return lexflags.LikeNum(text)
	case "sv":
		return lexflags.LikeNumSV(text)
	default:
		return false
	}
}

// StringStore returns the underlying StringStore.
func (v *Vocab) StringStore() *StringStore { return v.strings }

// Vectors returns the bundle-loaded *Vectors, or nil if vectors haven't been
// loaded yet (e.g. en_core_web_sm-shape bundles where vectors are empty).
func (v *Vocab) Vectors() *Vectors { return v.vectors }

// SetVectors attaches a *Vectors to the Vocab. Called by bundle.FromDisk
// after LoadVectorsDir. The Vocab does not own the *Vectors lifecycle; the
// bundle keeps a reference too.
func (v *Vocab) SetVectors(vec *Vectors) { v.vectors = vec }

// Get returns the Lexeme for str, computing and caching it if necessary.
// Always returns a non-nil pointer.
//
// Despite the name, Get writes: on cache miss it inserts a fresh Lexeme
// into v.lexemes AND interns five strings (orth, prefix, suffix, shape,
// lower) into v.strings via NewLexeme. Both maps are unsynchronized; not
// safe to call concurrently on a shared *Vocab.
func (v *Vocab) Get(str string) *Lexeme {
	h := v.strings.Hash(str)
	if lex, ok := v.lexemes[h]; ok {
		return lex
	}
	lex := newLexeme(v.strings, str, v.LikeNum(str))
	v.lexemes[h] = lex
	return lex
}

// GetByHash returns the cached Lexeme for an orth hash. Returns nil if the
// hash has not been seen via Get. Does NOT auto-compute (matches spaCy's
// `vocab[hash]` raising KeyError for unknown hashes after store-only adds).
func (v *Vocab) GetByHash(h uint64) *Lexeme {
	return v.lexemes[h]
}
