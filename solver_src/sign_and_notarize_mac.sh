#!/bin/bash
# Build, sign and notarize FODC_Solver for distribution to other Macs, so that
# Gatekeeper does not block it.  Requires a paid Apple Developer account.
#
# One-time setup (on your Mac):
#   1. In Xcode > Settings > Accounts (or developer.apple.com), create a
#      "Developer ID Application" certificate; it appears in Keychain Access.
#      Its name looks like:  Developer ID Application: Tyrone Fernando (ABCDE12345)
#   2. Store notarization credentials (uses an app-specific password from
#      appleid.apple.com):
#        xcrun notarytool store-credentials FODC-notary \
#              --apple-id you@example.com --team-id ABCDE12345
#
# Then:
#   export FODC_CODESIGN_IDENTITY="Developer ID Application: Tyrone Fernando (ABCDE12345)"
#   PYTHON=/opt/anaconda3/bin/python3 bash sign_and_notarize_mac.sh
set -euo pipefail
cd "$(dirname "$0")"
: "${FODC_CODESIGN_IDENTITY:?Set FODC_CODESIGN_IDENTITY to your Developer ID Application identity}"
PROFILE=${FODC_NOTARY_PROFILE:-FODC-notary}

bash build_solver_mac.sh                      # builds and signs (identity read by fodc_engine.spec)

echo "Verifying signature..."
codesign --verify --strict --verbose=2 ../bin/FODC_Solver
codesign -dvv ../bin/FODC_Solver 2>&1 | grep -E "Authority|TeamIdentifier|Runtime" || true

echo "Submitting to Apple for notarization (a few minutes)..."
rm -f /tmp/FODC_Solver_notarize.zip
ditto -c -k --keepParent ../bin/FODC_Solver /tmp/FODC_Solver_notarize.zip
xcrun notarytool submit /tmp/FODC_Solver_notarize.zip --keychain-profile "$PROFILE" --wait
# A bare executable cannot be stapled; Gatekeeper checks the notarization online
# the first time the engine runs on another Mac.
spctl --assess --type execute --verbose ../bin/FODC_Solver || \
    echo "(spctl may report 'rejected' for command-line tools that are not app bundles; the notarization is still recorded)"
echo "Done: ../bin/FODC_Solver is signed and notarized."
