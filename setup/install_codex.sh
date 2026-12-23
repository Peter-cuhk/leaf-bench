#!/bin/bash
# Optional: download the Codex CLI release used in the paper (0.163.0, Linux x86_64) into third_party/codex/, for an exact
# reproduction. Any other recent Codex on your PATH works too.
#   bash setup/install_codex.sh
# Once installed, run_env.sh uses it for --harness codex (unless LFF_CODEX_BIN is set). A `codex` already on your PATH is
# not changed; the login (~/.codex/auth.json, see docs/USAGE.md section 4.2) is shared.
set -euo pipefail
VERSION=0.163.0
SHA256=399ff69c431c066e40de318fba45c2b07f45a76b19939d247ee4828fc70c4215
NAME=codex-x86_64-unknown-linux-musl
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DST="$ROOT/third_party/codex/$VERSION"
[ "$(uname -sm)" = "Linux x86_64" ] || { echo "needs Linux x86_64, this is $(uname -sm)"; exit 1; }
check() { echo "$SHA256  $1" | sha256sum --check --status; }
if [ -x "$DST/codex" ] && check "$DST/codex"; then
  echo "Codex $VERSION already in $DST"
else
  TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
  curl -fL --retry 3 -o "$TMP/codex.tar.gz" \
    "https://github.com/openai/codex/releases/download/rust-v$VERSION/$NAME.tar.gz"
  tar -xzf "$TMP/codex.tar.gz" -C "$TMP" "$NAME"
  check "$TMP/$NAME" || { echo "sha256 of the downloaded binary does not match $SHA256"; exit 1; }
  mkdir -p "$DST"
  install -m 755 "$TMP/$NAME" "$DST/codex"
  echo "installed Codex $VERSION in $DST"
fi
AUTH="${LFF_CODEX_AUTH_HOME:-${CODEX_HOME:-$HOME/.codex}}/auth.json"
[ -f "$AUTH" ] && echo "login found: $AUTH" || echo "no login yet: run  $DST/codex login  (add --device-auth on a machine without a browser)"
