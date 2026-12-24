#!/usr/bin/env bash
# Print the pinned version of a dev/CI tool.
#
# Every pin lives in exactly one place — .pre-commit-config.yaml for the tools
# that also run as local hooks, requirements-ci.txt for the ones only CI runs,
# requirements-publish.txt (hash-locked) for the packaging toolchain — and the
# workflows resolve it from there rather than repeating it in an env var that
# has to be kept in step by hand. Dependabot bumps all three files.
#
#   usage: scripts/tool_version.sh ruff-pre-commit   # a pre-commit repo name
#          scripts/tool_version.sh bandit            # a requirements pin
#
# Assign the result to a variable before using it: `set -e` stops on a failed
# assignment, but not on a failed substitution inside another command.
set -euo pipefail

name="${1:?usage: tool_version.sh <pre-commit repo name | requirements pin name>}"
pre_commit="${2:-.pre-commit-config.yaml}"
requirements="${3:-requirements-ci.txt}"
publish="${4:-requirements-publish.txt}"

# The `rev:` on the first line following the matching `repo:` entry.
version="$(awk -v repo="$name" '
  $0 ~ "repo:.*/" repo "$" { found = 1; next }
  found && $1 == "rev:" { sub(/^v/, "", $2); print $2; exit }
' "$pre_commit")"

if [ -z "$version" ]; then
  # A `name==version` line, ignoring comments and extras. In the hash-locked
  # file the pin ends in a line continuation (`build==1.6.1 \`), which goes too.
  version="$(awk -v pkg="$name" -F'==' '
    /^[[:space:]]*#/ { next }
    $1 == pkg { gsub(/[[:space:]\\]/, "", $2); print $2; exit }
  ' "$requirements" "$publish")"
fi

if [ -z "$version" ]; then
  echo "no pin found for $name in $pre_commit, $requirements or $publish" >&2
  exit 1
fi
echo "$version"
