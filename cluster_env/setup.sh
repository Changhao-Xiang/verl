#!/usr/bin/env bash
set -euo pipefail
profile="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
zfs_root="${ZFS_USER_ROOT:-/home/zfs01/xiangch}"
venv_dir="${VERL_VENV_DIR:-$zfs_root/envs/verl-cu129}"
uv="${UV_BIN:-$venv_dir/uv-tools/uv}"
if [[ ! -x "$uv" ]]; then
    uv="$(command -v uv)"
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-$zfs_root/.cache/uv}"
export UV_HTTP_TIMEOUT=1800
export UV_CONCURRENT_DOWNLOADS=4
export UV_PYTHON_DOWNLOADS=never
export UV_PROJECT_ENVIRONMENT="$venv_dir"

test -x "$uv"
test -x /usr/bin/python3.12
test -x /home/nfs04/cuda_tools/cuda-12.9/bin/nvcc

header_root="$venv_dir/python-dev-cu129"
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
echo "Shared cu129 environment ready at $UV_PROJECT_ENVIRONMENT"
