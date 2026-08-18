#!/usr/bin/env bash
# Fetch checksum-pinned Swedish spaCy 3.8.0 bundles and the tokenizer corpus.
# The downloaded model and corpus directories are gitignored.

set -euo pipefail

REPO_ROOT="$(CDPATH= cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="$REPO_ROOT/testdata/models"
CORPORA="$REPO_ROOT/testdata/corpora"
MODEL_VERSION="3.8.0"
MODEL_SELECTOR="${1:-all}"
UD_COMMIT="a409eb7dda6817b4a566bc947709850fcef3381c"
MODEL_MARKER=".gospacy-verified-sha256"

mkdir -p "$MODELS" "$CORPORA"

TEMP_DIRS=()
cleanup() {
  local tmp_dir
  for tmp_dir in "${TEMP_DIRS[@]}"; do
    rm -rf "$tmp_dir"
  done
}
trap cleanup EXIT

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "need sha256sum or shasum to verify model downloads" >&2
    return 1
  fi
}

tree_digest() {
  local root="$1"
  local manifest="$2"
  if [ -n "$(find "$root" -type l -print -quit)" ]; then
    echo "refusing symlinks in model directory: $root" >&2
    return 1
  fi
  (
    cd "$root"
    find . -type f ! -name "$MODEL_MARKER" -print | LC_ALL=C sort | while IFS= read -r file; do
      printf '%s  %s\n' "$(sha256_file "$file")" "$file"
    done
  ) >"$manifest"
  sha256_file "$manifest"
}

write_model_marker() {
  local target="$1"
  local archive_sha="$2"
  local tree_sha="$3"
  printf 'archive=%s\ntree=%s\n' "$archive_sha" "$tree_sha" >"$target/$MODEL_MARKER"
}

verify_model_marker() {
  local target="$1"
  local archive_sha="$2"
  local tree_sha="$3"
  local work_dir="$4"
  local marker="$target/$MODEL_MARKER"
  [ -f "$marker" ] || return 1
  [ "$(sed -n 's/^archive=//p' "$marker")" = "$archive_sha" ] || return 1
  [ "$(sed -n 's/^tree=//p' "$marker")" = "$tree_sha" ] || return 1
  local actual_tree
  actual_tree="$(tree_digest "$target" "$work_dir/tree.manifest")" || return 1
  [ "$actual_tree" = "$tree_sha" ]
}

download_model() {
  local model="$1"
  local expected="$2"
  local expected_tree="$3"
  local target="$MODELS/$model"

  local tmp_dir
  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/gospacy-sv-model.XXXXXX")"
  TEMP_DIRS+=("$tmp_dir")

  if [ -d "$target" ] && verify_model_marker "$target" "$expected" "$expected_tree" "$tmp_dir"; then
    echo "$model already present with verified contents: $target"
    return
  fi

  local archive="$tmp_dir/$model-$MODEL_VERSION.tar.gz"
  local url="https://github.com/explosion/spacy-models/releases/download/$model-$MODEL_VERSION/$model-$MODEL_VERSION.tar.gz"

  echo "downloading $model $MODEL_VERSION"
  if ! curl --fail --location --retry 3 --output "$archive" "$url"; then
    return 1
  fi

  local actual
  actual="$(sha256_file "$archive")"
  if [ "$actual" != "$expected" ]; then
    echo "checksum mismatch for $model: expected $expected, got $actual" >&2
    return 1
  fi

  tar -xzf "$archive" -C "$tmp_dir"
  local source="$tmp_dir/$model-$MODEL_VERSION/$model/$model-$MODEL_VERSION"
  if [ ! -f "$source/meta.json" ] || [ ! -f "$source/config.cfg" ]; then
    echo "unexpected archive layout for $model: missing bundle in $source" >&2
    return 1
  fi

  local source_digest
  source_digest="$(tree_digest "$source" "$tmp_dir/source.manifest")"
  if [ "$source_digest" != "$expected_tree" ]; then
    echo "tree checksum mismatch for $model: expected $expected_tree, got $source_digest" >&2
    return 1
  fi

  if [ -d "$target" ]; then
    local target_digest
    target_digest="$(tree_digest "$target" "$tmp_dir/target.manifest")"
    if [ "$target_digest" != "$expected_tree" ]; then
      echo "existing $model differs from the checksum-verified release: $target" >&2
      echo "move the existing directory aside and rerun this command" >&2
      return 1
    fi
    write_model_marker "$target" "$expected" "$expected_tree"
    echo "verified existing $model against the pinned release: $target"
    return
  fi

  cp -R "$source" "$target"
  write_model_marker "$target" "$expected" "$expected_tree"
  echo "installed $model at $target"
}

case "$MODEL_SELECTOR" in
  all)
    download_model sv_core_news_sm 027c2f594b23d4f6f51080c462cc22fa986091fd32bea102b04ee3639f313dec 5fc6d3cbc9d62d711880fb17ff33157ac48b8924cad99bfb490c16ab6535d0ce
    download_model sv_core_news_md 57e20b2c301bfd18805ae95da728f69c6e510b77ebb5fc07826e970abf9c30cd 0b6a347477051a9bfc6bb64d0c65abf2de453e9a052209b046a1014ef4a66807
    download_model sv_core_news_lg 82a4b3d96e643f9d5c559536a7d6e500a35504aaf84d31b42cc415bbd3f4e788 2860e878da18e0eb8f8a89be16c5ddfdc0f0928652837105d1ce23864b34f304
    ;;
  sv_core_news_sm)
    download_model sv_core_news_sm 027c2f594b23d4f6f51080c462cc22fa986091fd32bea102b04ee3639f313dec 5fc6d3cbc9d62d711880fb17ff33157ac48b8924cad99bfb490c16ab6535d0ce
    ;;
  sv_core_news_md)
    download_model sv_core_news_md 57e20b2c301bfd18805ae95da728f69c6e510b77ebb5fc07826e970abf9c30cd 0b6a347477051a9bfc6bb64d0c65abf2de453e9a052209b046a1014ef4a66807
    ;;
  sv_core_news_lg)
    download_model sv_core_news_lg 82a4b3d96e643f9d5c559536a7d6e500a35504aaf84d31b42cc415bbd3f4e788 2860e878da18e0eb8f8a89be16c5ddfdc0f0928652837105d1ce23864b34f304
    ;;
  corpus-only)
    ;;
  *)
    echo "unknown Swedish asset selector: $MODEL_SELECTOR" >&2
    echo "expected all, corpus-only, sv_core_news_sm, sv_core_news_md, or sv_core_news_lg" >&2
    exit 2
    ;;
esac

if [ "${GOSPACY_MODELS_ONLY:-0}" != "1" ]; then
  UD_DIR="$CORPORA/ud-swedish-talbanken"
  if [ -d "$UD_DIR" ]; then
    if [ "$(git -C "$UD_DIR" rev-parse HEAD)" != "$UD_COMMIT" ] || \
       [ -n "$(git -C "$UD_DIR" status --porcelain --untracked-files=all)" ]; then
      echo "existing Swedish corpus is not the clean pinned commit $UD_COMMIT: $UD_DIR" >&2
      exit 1
    fi
  else
    UD_TMP="$(mktemp -d "$CORPORA/.ud-swedish-talbanken.XXXXXX")"
    TEMP_DIRS+=("$UD_TMP")
    git -C "$UD_TMP" init
    git -C "$UD_TMP" remote add origin https://github.com/UniversalDependencies/UD_Swedish-Talbanken.git
    git -C "$UD_TMP" fetch --depth=1 origin "$UD_COMMIT"
    git -C "$UD_TMP" checkout --detach FETCH_HEAD
    mv "$UD_TMP" "$UD_DIR"
  fi
fi

echo "Swedish assets ready. See testdata/ATTRIBUTION.md for licenses."
