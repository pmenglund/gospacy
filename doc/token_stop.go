package doc

import "github.com/bioshock/gospacy/v3/vocab"

// IsStop reports whether t is a stop word for v's language. The check uses
// t.Lower (already lower-cased and interned by the tokenizer); v.StringStore()
// resolves the hash back to a string and the Vocab dispatches to its language
// stop-word table.
//
// Returns false if t.Lower cannot be resolved (Lower not yet populated,
// or the store has not interned the lower-cased form).
func (t Token) IsStop(v *vocab.Vocab) bool {
	if v == nil {
		return false
	}
	lower, ok := v.StringStore().Lookup(t.Lower)
	if !ok {
		return false
	}
	return v.IsStop(lower)
}
