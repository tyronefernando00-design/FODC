#!/usr/bin/env python3
"""Copy the licence files of every package bundled into FODC_Solver.

Run by the build scripts inside the build environment:
    python collect_licenses.py <output-folder>
Writes <output-folder>/THIRD_PARTY_LICENSES/<package>/... using the licence
files shipped with each installed package, plus Python's own licence.
"""
import shutil
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

PACKAGES = ['sympy', 'mpmath', 'gmpy2', 'python-flint', 'numpy', 'scipy', 'z3-solver', 'pyinstaller']
NAMES = ('license', 'licence', 'copying', 'notice', 'authors')


def main(out):
    dest = Path(out) / 'THIRD_PARTY_LICENSES'
    dest.mkdir(parents=True, exist_ok=True)
    found = []
    for pkg in PACKAGES:
        try:
            dist = metadata.distribution(pkg)
        except metadata.PackageNotFoundError:
            print('not installed:', pkg)
            continue
        target = dest / f'{pkg}-{dist.version}'
        target.mkdir(exist_ok=True)
        n = 0
        for f in dist.files or []:
            name = Path(str(f)).name.lower()
            if any(name.startswith(k) for k in NAMES) or '/licenses/' in str(f).lower():
                src = Path(dist.locate_file(f))
                if src.is_file():
                    # keep the sub-path in the name so equal file names do not overwrite
                    flat = str(f).replace('\\', '/').split('.dist-info/')[-1].replace('/', '__')
                    shutil.copy(src, target / flat)
                    n += 1
        if n == 0:
            # some wheels (e.g. z3-solver) keep the licence inside the package folder
            for f in dist.files or []:
                if Path(str(f)).name.lower().startswith(NAMES) and Path(dist.locate_file(f)).is_file():
                    shutil.copy(dist.locate_file(f), target / str(f).replace('/', '__')); n += 1
        lic = dist.metadata.get('License-Expression') or dist.metadata.get('License') or ''
        if n == 0:
            urls = [v for k, v in dist.metadata.items() if k in ('Home-page', 'Project-URL')]
            (target / 'LICENSE_NOTE.txt').write_text(
                f'The installed {pkg} package contains no licence file.\n'
                f'Licence according to its metadata: {lic.splitlines()[0] if lic else "unknown"}.\n'
                'Full text: see the project page: ' + '; '.join(urls) + '\n', encoding='utf-8')
        (target / 'METADATA_LICENSE.txt').write_text(
            f'{pkg} {dist.version}\nLicense (from package metadata): {lic.splitlines()[0] if lic else "see files"}\n',
            encoding='utf-8')
        found.append(f'{pkg} {dist.version}: {n} licence file(s)')
    # Python itself
    pydest = dest / f'python-{sys.version.split()[0]}'
    pydest.mkdir(exist_ok=True)
    for cand in (Path(sysconfig.get_paths()['stdlib']) / 'LICENSE.txt',
                 Path(sys.base_prefix) / 'LICENSE.txt',
                 Path(sys.base_prefix) / 'lib' / f'python{sys.version_info[0]}.{sys.version_info[1]}' / 'LICENSE.txt'):
        if cand.is_file():
            shutil.copy(cand, pydest / 'LICENSE.txt')
            found.append(f'python {sys.version.split()[0]}: LICENSE.txt')
            break
    else:
        (pydest / 'LICENSE.txt').write_text('Python Software Foundation License; see https://docs.python.org/3/license.html\n',
                                            encoding='utf-8')
        found.append('python: PSF licence reference')
    print('\n'.join(found))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
