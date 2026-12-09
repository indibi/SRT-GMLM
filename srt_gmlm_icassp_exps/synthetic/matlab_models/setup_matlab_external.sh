#!/bin/bash
# Extract SparseReg.mltbx and TensorReg.mltbx into external/{SparseReg,TensorReg}
# and verify TensorToolbox + MEX compatibility under MATLAB/2025b.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
EXT_DIR="${REPO_ROOT}/external"

echo "Repo root: ${REPO_ROOT}"
echo "External dir: ${EXT_DIR}"

extract_mltbx() {
    local name="$1"
    local mltbx="${EXT_DIR}/${name}.mltbx"
    local target="${EXT_DIR}/${name}"
    if [ ! -f "${mltbx}" ]; then
        echo "ERROR: Missing ${mltbx}" >&2
        exit 1
    fi
    if [ -d "${target}" ] && [ -f "${target}/Contents.m" ]; then
        echo "[OK] ${target} already extracted."
        return
    fi
    echo "Extracting ${mltbx} -> ${target} ..."
    local tmpdir
    tmpdir="$(mktemp -d)"
    unzip -q "${mltbx}" "fsroot/*" -d "${tmpdir}"
    rm -rf "${target}"
    mv "${tmpdir}/fsroot" "${target}"
    rm -rf "${tmpdir}"
    echo "[OK] Extracted ${target}."
}

extract_mltbx "SparseReg"
extract_mltbx "TensorReg"

if [ ! -d "${EXT_DIR}/tensor_toolbox-v3.8" ]; then
    echo "ERROR: Missing ${EXT_DIR}/tensor_toolbox-v3.8" >&2
    exit 1
fi
echo "[OK] Found ${EXT_DIR}/tensor_toolbox-v3.8."

# Patch TensorReg for tensor_toolbox-v3.8 compatibility:
# In tensor_toolbox-v3.8, ktensor.U / ttensor.U is a column cell array (d x 1), and
# overloaded subsref makes {beta.U{d:-1:j+1}, ...} only return the first element.
# Using [beta.U(d:-1:j+1).', {cumkr}] cleanly produces a 1 x (d-j+1) cell array.
python3 - "${EXT_DIR}/TensorReg" <<'PY'
import sys
from pathlib import Path

tr_dir = Path(sys.argv[1])
patches = [
    ("kruskal_reg.m", "[beta.U(d:-1:j+1),cumkr]", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkr}]"),
    ("kruskal_reg.m", "{beta.U{d:-1:j+1},cumkr}", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkr}]"),
    ("kruskal_reg.m", "[beta.U(d:-1:j+1).',{cumkr}]", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkr}]"),
    ("kruskal_sparsereg.m", "[beta.U(d:-1:j+1),cumkr]", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkr}]"),
    ("kruskal_sparsereg.m", "{beta.U{d:-1:j+1},cumkr}", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkr}]"),
    ("kruskal_sparsereg.m", "[beta.U(d:-1:j+1).',{cumkr}]", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkr}]"),
    ("kruskal_sparsereg.m", "tenmat(beta,1:d)", "tenmat(full(beta),1:d)"),
    ("tucker_reg.m", "[beta.U(d:-1:j+1),cumkron]", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkron}]"),
    ("tucker_reg.m", "{beta.U{d:-1:j+1},cumkron}", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkron}]"),
    ("tucker_reg.m", "[beta.U(d:-1:j+1).',{cumkron}]", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkron}]"),
    ("tucker_sparsereg.m", "[beta.U(d:-1:j+1),cumkron]", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkron}]"),
    ("tucker_sparsereg.m", "{beta.U{d:-1:j+1},cumkron}", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkron}]"),
    ("tucker_sparsereg.m", "[beta.U(d:-1:j+1).',{cumkron}]", "[reshape(beta.U(d:-1:j+1),1,[]),{cumkron}]"),
    ("tucker_sparsereg.m", "tenmat(beta,1:d)", "tenmat(full(beta),1:d)"),
]
for fname, old, new in patches:
    p = tr_dir / fname
    if p.is_file():
        txt = p.read_text()
        if old in txt:
            p.write_text(txt.replace(old, new))
            print(f"[PATCH] Updated {fname}: {old} -> {new}")
PY

echo "Verifying MATLAB/2025b + GCC/12.3.0 paths and MEX binaries..."
module load GCC/12.3.0 MATLAB/2025b

VERIFY_M="$(mktemp /tmp/verify_tensorreg_XXXXXX.m)"
trap 'rm -f "${VERIFY_M}"' EXIT

cat > "${VERIFY_M}" <<EOF
addpath('${EXT_DIR}/tensor_toolbox-v3.8');
addpath('${EXT_DIR}/SparseReg');
addpath('${EXT_DIR}/TensorReg');
fprintf('tensor_toolbox: %s\n', which('tensor'));
fprintf('SparseReg:      %s\n', which('glm_sparsereg'));
fprintf('TensorReg:      %s\n', which('kruskal_reg'));

% Smoke-test SparseReg MEX (glm_sparsereg logistic)
rng(0);
X = randn(40, 6);
y = double(rand(40, 1) > 0.5);
try
    b = glm_sparsereg(X, y, 0.5, 'logistic', 'penalty', 'enet', 'penparam', 1);
    fprintf('[OK] SparseReg MEX works natively (nnz=%d/%d)\n', nnz(b), numel(b));
catch ME
    fprintf('[WARN] SparseReg MEX failed: %s\nRecompiling Fortran MEX files with gfortran...\n', ME.message);
    cd('${EXT_DIR}/SparseReg/private');
    delete('*.o', '*.mod', '*.mexa64');
    mex -v FC=gfortran -c sparsereg.F90;
    mex FC=gfortran penalty.F90 sparsereg.o;
    mex FC=gfortran lsqmaxlambda.F90 sparsereg.o;
    mex FC=gfortran lsqsparse.F90 sparsereg.o;
    mex FC=gfortran lsqthresholding.F90 sparsereg.o;
    mex FC=gfortran glmsparse.F90 sparsereg.o;
    mex FC=gfortran glmthresholding.F90 sparsereg.o;
    mex FC=gfortran glmmaxlambda.F90 sparsereg.o;
    copyfile('penalty.mexa64', '${EXT_DIR}/TensorReg/private/penalty.mexa64');
    copyfile('lsqthresholding.mexa64', '${EXT_DIR}/TensorReg/private/lsqthresholding.mexa64');
    cd('${REPO_ROOT}');
    b = glm_sparsereg(X, y, 0.5, 'logistic', 'penalty', 'enet', 'penparam', 1);
    fprintf('[OK] Recompiled SparseReg/TensorReg MEX works (nnz=%d/%d)\n', nnz(b), numel(b));
end

% Smoke-test TensorReg kruskal_reg, kruskal_sparsereg, tucker_reg
M = randn(4, 4, 4, 30);
y2 = double(rand(30, 1) > 0.5);
X0 = ones(30, 1);
[~, b_cp] = kruskal_reg(X0, M, y2, 1, 'binomial', 'MaxIter', 5, 'Replicates', 1);
[~, b_scp] = kruskal_sparsereg(X0, M, y2, 1, 'binomial', 1.0, 'enet', 1, 'B0', b_cp, 'PenaltyMaxIter', 5);
[~, b_tk] = tucker_reg(X0, M, y2, [1 1 1], 'binomial', 'MaxIter', 5, 'Replicates', 1);
fprintf('[OK] kruskal_reg (class=%s), kruskal_sparsereg (class=%s), tucker_reg (class=%s)\n', ...
    class(b_cp), class(b_scp), class(b_tk));
EOF

matlab -batch "run('${VERIFY_M}')"
