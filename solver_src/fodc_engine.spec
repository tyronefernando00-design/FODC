# PyInstaller spec for FODC_Solver (FODC V1.0).  Build with:  pyinstaller --noconfirm fodc_engine.spec
# Default: a folder build, dist/FODC_Solver/ (FODC_Solver plus _internal/). It starts much faster than a
# single self-extracting file, whose libraries macOS re-checks on every run. Set FODC_ONEDIR=0 for a single file.
import os, glob
from PyInstaller.utils.hooks import collect_all, collect_submodules

here = os.path.abspath(os.getcwd())
local = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(here, '*.py'))
               if not os.path.basename(f).startswith(('test_', 'case_', 'edge')) and
               os.path.basename(f) not in ('fodc_engine.py',))
datas, binaries, hidden = [], [], list(local)
for pkg in ('z3', 'gmpy2', 'flint'):     # native libraries: Z3 (ctypes), GMP/MPFR/MPC for gmpy2, FLINT (V2.0.0)
    try:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hidden += h
    except Exception as exc:
        print('WARNING: could not collect', pkg, exc)
hidden += collect_submodules('mpmath') + ['scipy.linalg', 'scipy.special', 'numpy', 'gmpy2',
           # loaded lazily by CPython for very large integers (int division, int<->str)
           '_pylong', 'decimal', '_decimal', '_pydecimal', 'stage_deadline', 'flint_accel', 'det_float64']

a = Analysis(['fodc_engine.py'], pathex=[here], binaries=binaries, datas=datas,
             hiddenimports=hidden, excludes=['tkinter', 'matplotlib', 'IPython', 'pandas', 'PyQt5', 'PySide6'],
             noarchive=False)
pyz = PYZ(a.pure)
# macOS code signing (optional): set FODC_CODESIGN_IDENTITY="Developer ID Application: Name (TEAMID)"
sign = dict(codesign_identity=os.environ.get('FODC_CODESIGN_IDENTITY') or None,
            entitlements_file=os.path.join(here, 'entitlements_mac.plist')
            if os.environ.get('FODC_CODESIGN_IDENTITY') else None)
if os.environ.get('FODC_ONEDIR', '1') != '0':
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='FODC_Solver', console=True, upx=False, **sign)
    coll = COLLECT(exe, a.binaries, a.datas, name='FODC_Solver', upx=False)
else:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name='FODC_Solver', console=True, upx=False,
              runtime_tmpdir=None, **sign)
