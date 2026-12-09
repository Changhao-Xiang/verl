#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
profile="$root/cluster_env"
source_dir="$root/.venvs/verl-vqa-v0.8.0"
revision=7aed6b230776f963fa09509c10d9c3a767d1102c
uv="$root/.venvs/uv-tools/uv"
export UV_CACHE_DIR="$root/.venvs/uv-cache"
export UV_HTTP_TIMEOUT=1800
export UV_CONCURRENT_DOWNLOADS=4
export UV_PYTHON_DOWNLOADS=never
export UV_PROJECT_ENVIRONMENT="$root/.venv-opd-vqa-cu129"

test -x "$uv"
test -x /usr/bin/python3.12
test -x /home/nfs04/cuda_tools/cuda-12.9/bin/nvcc
if [[ ! -d "$source_dir" ]]; then
    git -c safe.directory="$root" -C "$root" worktree add --detach "$source_dir" "$revision"
fi
actual=$(git -c safe.directory="$source_dir" -C "$source_dir" rev-parse HEAD)
[[ "$actual" == "$revision" ]]
if git -c safe.directory="$source_dir" -C "$source_dir" apply --reverse --check "$profile/compat.patch"; then
    echo 'Compatibility patch already applied'
else
    git -c safe.directory="$source_dir" -C "$source_dir" apply --check "$profile/compat.patch"
    git -c safe.directory="$source_dir" -C "$source_dir" apply "$profile/compat.patch"
fi
git -c safe.directory="$source_dir" -C "$source_dir" diff --check

header_root="$root/.venvs/python-dev-cu129"
if [[ ! -f "$header_root/extracted/usr/include/python3.12/Python.h" ]]; then
    archive="$profile/libpython3.12-dev_3.12.3-1_amd64.deb"
    expected=0e910fa93c0a5f52a46600a47d8bdbcf5fed68f6a79a3180b878bb9ba67fb6d68f098996b547277237edc6a8523db13aa9db75f91da48b1ae73a3ec436f556db
    actual=$(sha512sum "$archive")
    [[ "${actual%% *}" == "$expected" ]]
    mkdir -p "$header_root/extracted"
    dpkg-deb -x "$archive" "$header_root/extracted"
fi
"$uv" sync --project "$profile" --frozen --python /usr/bin/python3.12
"$uv" pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
echo 'Shared cu129 environment and source ready'
