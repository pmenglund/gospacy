package vocab

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestVocab_GetCaches(t *testing.T) {
	v := NewVocab()
	lex1 := v.Get("hello")
	lex2 := v.Get("hello")
	require.Same(t, lex1, lex2, "Vocab.Get must return the same pointer for repeated calls")
}

func TestVocab_GetByHash(t *testing.T) {
	v := NewVocab()
	lex := v.Get("hello")
	got := v.GetByHash(lex.Orth)
	require.Same(t, lex, got)
}

func TestVocab_GetByHash_NotInterned(t *testing.T) {
	v := NewVocab()
	got := v.GetByHash(uint64(0xdeadbeefcafef00d))
	require.Nil(t, got)
}

func TestVocab_StringStoreAccessor(t *testing.T) {
	v := NewVocab()
	v.Get("x")
	require.NotNil(t, v.StringStore())
	_, ok := v.StringStore().Get("x")
	require.True(t, ok)
}

func TestNewVocabForLanguage(t *testing.T) {
	en := NewVocab()
	require.Equal(t, "en", en.Language())

	sv, err := NewVocabForLanguage("sv")
	require.NoError(t, err)
	require.Equal(t, "sv", sv.Language())
	require.Equal(t, "sv", sv.Clone().Language())

	_, err = NewVocabForLanguage("de")
	require.ErrorContains(t, err, "unsupported language")
}

func TestVocab_LanguageSpecificLexicalAttributes(t *testing.T) {
	en := NewVocab()
	sv, err := NewVocabForLanguage("sv")
	require.NoError(t, err)

	require.True(t, en.Get("twenty").LikeNum)
	require.False(t, en.Get("två").LikeNum)
	require.True(t, sv.Get("två").LikeNum)
	require.False(t, sv.Get("twenty").LikeNum)
	require.True(t, sv.Get("1.000").LikeNum)
	require.True(t, sv.Get("3/4").LikeNum)

	require.True(t, sv.IsStop("OCH"))
	require.True(t, IsStopSV("också"))
	require.False(t, sv.IsStop("skärgård"))
}

func TestVocabCloneDeepCopiesLexemes(t *testing.T) {
	source, err := NewVocabForLanguage("sv")
	require.NoError(t, err)
	sourceLexeme := source.Get("svenska")
	clone := source.Clone()
	cloneLexeme := clone.GetByHash(sourceLexeme.Orth)

	require.NotSame(t, sourceLexeme, cloneLexeme)
	require.Equal(t, sourceLexeme, cloneLexeme)
	cloneLexeme.LikeNum = !sourceLexeme.LikeNum
	cloneLexeme.IsAlpha = !sourceLexeme.IsAlpha
	require.NotEqual(t, sourceLexeme.LikeNum, cloneLexeme.LikeNum)
	require.NotEqual(t, sourceLexeme.IsAlpha, cloneLexeme.IsAlpha)
}
