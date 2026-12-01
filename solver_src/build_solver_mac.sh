#!/bin/bash
# Build the standalone FODC Solver (FODC_Solver) on macOS (run on the Mac type you ship to:
# Apple-silicon builds run on Apple silicon; Intel builds on Intel).
# Usage:  cd solver_src && bash build_solver_mac.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" -m venv .build_venv
source .build_venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pyinstaller
python -m PyInstaller --noconfirm --clean fodc_engine.spec
mkdir -p ../bin
rm -rf ../bin/FODC_Solver ../bin/_internal
cp -R dist/FODC_Solver/. ../bin/         # FODC_Solver and its _internal/ folder, side by side
chmod +x ../bin/FODC_Solver
xattr -dr com.apple.quarantine ../bin 2>/dev/null || true
python collect_licenses.py ..          # writes ../THIRD_PARTY_LICENSES
echo "Built ../bin/FODC_Solver ; running self-test..."
../bin/FODC_Solver --version
../bin/FODC_Solver --self-test
deactivate
