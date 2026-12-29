#!/bin/zsh
set -eu
cd "$(dirname "$0")"

npm run format
npm run format:python
