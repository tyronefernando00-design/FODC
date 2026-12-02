#!/bin/bash
# Assemble the files end users need into  FODC_V1.0_<platform>.zip  (one level
# above the FODC folder).  Run after build_solver_mac.sh / build_solver_linux.sh.
#   cd solver_src && bash make_distribution.sh
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
VER=V1.0
case "$(uname -s)" in
  Darwin) PLAT="macOS-$(uname -m)";;
  Linux)  PLAT="Linux-$(uname -m)";;
  *)      PLAT="$(uname -s)";;
esac
OUT=$(mktemp -d)/FODC_$VER
mkdir -p "$OUT/matlab" "$OUT/bin"
[ -f "$ROOT/bin/FODC_Solver" ] || [ -f "$ROOT/bin/FODC_Solver.exe" ] || \
    { echo "No FODC Solver in $ROOT/bin: run the build script first."; exit 1; }
cp "$ROOT"/matlab/FODC.m "$ROOT"/matlab/FODC_demo.m "$ROOT"/matlab/FODC_acceptance_tests.m "$OUT/matlab/"
for f in FODC_Solver FODC_Solver.exe; do [ -f "$ROOT/bin/$f" ] && cp "$ROOT/bin/$f" "$OUT/bin/"; done
for f in README.md USER_GUIDE.md docs/USER_GUIDE.pdf LICENSE.txt CITATION.cff docs/THIRD_PARTY_NOTICES.txt docs/CHANGELOG.md; do
    [ -f "$ROOT/$f" ] && cp "$ROOT/$f" "$OUT/"
done
[ -d "$ROOT/THIRD_PARTY_LICENSES" ] && cp -R "$ROOT/THIRD_PARTY_LICENSES" "$OUT/"
ZIP="$ROOT/../FODC_${VER}_${PLAT}.zip"
rm -f "$ZIP"
(cd "$(dirname "$OUT")" && zip -qry "$ZIP" "FODC_$VER")
echo "Distribution: $(cd "$(dirname "$ZIP")" && pwd)/$(basename "$ZIP")"
(cd "$(dirname "$OUT")" && find "FODC_$VER" -maxdepth 2 | sort)
