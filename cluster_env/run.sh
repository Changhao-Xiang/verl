#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/activate.sh"
if [[ $# -eq 0 ]]; then
    exec bash --noprofile --norc
fi
exec "$@"
