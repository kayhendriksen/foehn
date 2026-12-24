#!/usr/bin/env bash
# Check the built files in dist/, as ci.yml's build job does. Run it from the
# repository root, after a build. Each tool runs at its pinned version.
set -euo pipefail

twine="$(scripts/tool_version.sh twine)"
pydistcheck="$(scripts/tool_version.sh pydistcheck)"
wheel_contents="$(scripts/tool_version.sh check-wheel-contents)"

uvx "twine@${twine}" check dist/*

# pydistcheck's default list, except that it allows the root .gitignore hatch
# always ships; a nested one still fails. Passed here because 0.11.3 ignores
# this setting in pyproject.toml, where its size limit lives.
unexpected=(
  '*/appveyor.yml' '*/.appveyor.yml'
  '*/azure-pipelines.yml' '*/.azure-pipelines.yml'
  '*/.cirrus.star' '*/.cirrus.yml'
  '*/codecov.yml' '*/.codecov.yml'
  '*/.DS_Store' '*/*/.gitignore'
  '*/.gitpod.yml' '*/.hadolint.yaml'
  '*/.lycheecache' '*/.lycheeignore'
  '*/.readthedocs.yaml' '*/.travis.yml'
  '*/vsts-ci.yml' '*/.vsts-ci.yml'
  '*/.hypothesis/*'
)
args=()
for pattern in "${unexpected[@]}"; do
  args+=(--expected-files "!${pattern}")
done
uvx "pydistcheck@${pydistcheck}" --inspect "${args[@]}" dist/*

uvx "check-wheel-contents@${wheel_contents}" dist/*.whl
