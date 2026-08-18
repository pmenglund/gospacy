package sv

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/bioshock/gospacy/v3/tokenizer"
	"github.com/bioshock/gospacy/v3/vocab"
)

func TestMakeRules_SwedishDefaults(t *testing.T) {
	require.Len(t, Prefixes, 120)
	require.Len(t, Suffixes, 79)
	require.Len(t, Infixes, 12)
	require.Len(t, GeneratedExceptions, 483)

	rules, err := MakeRules()
	require.NoError(t, err)
	tk := tokenizer.New(rules)

	tests := []struct {
		name string
		text string
		want []string
		idx  []int
	}{
		{
			name: "colloquial and abbreviations",
			text: "driveru Driveru jan. H.K.H. i. m/s S:t",
			want: []string{"driver", "u", "Driver", "u", "jan.", "H.K.H.", "i", ".", "m/s", "S:t"},
			idx:  []int{0, 6, 8, 14, 16, 21, 28, 29, 31, 35},
		},
		{
			name: "url and swedish runes",
			text: "Läs https://www.exempel.se/sök?q=åäö nu.",
			want: []string{"Läs", "https://www.exempel.se/sök?q=åäö", "nu", "."},
			idx:  []int{0, 4, 37, 39},
		},
		{
			name: "swedish suffix and infix rules",
			text: "Anders' bil X' test katt's e-post ord--ord A:B abc,def",
			want: []string{"Anders'", "bil", "X'", "test", "katt's", "e-post", "ord", "--", "ord", "A", ":", "B", "abc", ",", "def"},
			idx:  []int{0, 8, 12, 15, 20, 27, 34, 37, 39, 43, 44, 45, 47, 50, 51},
		},
		{
			name: "whitespace and offsets",
			text: "å ä ö.\n  klart",
			want: []string{"å", "ä", "ö.", "\n  ", "klart"},
			idx:  []int{0, 2, 4, 6, 9},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tk.Tokenize(tt.text)
			require.Len(t, got, len(tt.want))
			for i := range got {
				require.Equal(t, tt.want[i], got[i].Orth, "token %d", i)
				require.Equal(t, tt.idx[i], got[i].Idx, "token %d", i)
			}
		})
	}
}

func TestMakeRules_SpecialCaseNorms(t *testing.T) {
	rules, err := MakeRules()
	require.NoError(t, err)
	v, err := vocab.NewVocabForLanguage("sv")
	require.NoError(t, err)

	d := tokenizer.New(rules).ToDoc(v, "driveru jan.")
	require.Len(t, d.Tokens, 3)
	require.Equal(t, "du", v.StringStore().LookupOrEmpty(d.Tokens[1].Norm))
	require.Equal(t, "januari", v.StringStore().LookupOrEmpty(d.Tokens[2].Norm))
}
