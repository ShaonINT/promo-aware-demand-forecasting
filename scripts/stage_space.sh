#!/usr/bin/env bash
# Build the Hugging Face Space folder from committed files only (git archive), so nothing
# untracked (data/, .env, results/) can reach the Space. Usage: scripts/stage_space.sh OUT_DIR
set -euo pipefail
out="${1:?usage: stage_space.sh OUT_DIR}"
rm -rf "$out" && mkdir -p "$out"
git archive HEAD pyproject.toml LICENSE README.md src serving docs/model_card.md docs/data_notes.md | tar -x -C "$out"
cp serving/SPACE_README.md "$out/README.md"
cp serving/Dockerfile "$out/Dockerfile"
cp .dockerignore "$out/.dockerignore"
rm "$out/serving/SPACE_README.md" "$out/serving/Dockerfile"
echo "Staged Space in $out:"; (cd "$out" && find . -type f | sort)
