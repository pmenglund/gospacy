// Package sv contains Swedish language defaults pinned to spaCy 3.8.14.
package sv

import "github.com/bioshock/gospacy/v3/tokenizer"

// MakeRules returns the compiled Swedish tokenizer rules: the base prefixes,
// Swedish suffixes and infixes, shared URL matcher, and merged base/Swedish
// exception table from spaCy's Swedish defaults.
func MakeRules() (*tokenizer.Rules, error) {
	return tokenizer.NewRules(tokenizer.RulesInput{
		Prefixes: Prefixes,
		Suffixes: Suffixes,
		Infixes:  Infixes,
		URLMatch: URLMatch,
		Specials: GeneratedExceptions,
	})
}
