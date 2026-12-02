"""Assemble a complete FODC download package for one platform.

Usage (from the repository root, after the solver has been built):
    python tools/make_package.py <platform-label> <solver> <third-party-licences-dir>

<solver> is the solver folder made by PyInstaller (solver_src/dist/FODC_Solver, holding
FODC_Solver[.exe] and _internal/), or the executable itself (e.g. bin/FODC_Solver), in which
case the _internal/ folder next to it is included too. Its contents go into bin/.
Symbolic links (used by the macOS Python framework) are kept as links in the zip.

Creates FODC_V1.0_<platform-label>.zip containing the MATLAB calculator,
the solver source code, the documentation and the FODC Solver already placed in bin/.
Python's zipfile records file permissions, so the solver stays executable
on macOS and Linux after unzipping.
"""
import os
import shutil
import sys
import stat
import zipfile

VERSION = "V1.0"
# Files placed at the top of the package (paths in the repository; the package keeps
# them at its top level, as in V1.0).
TOP_FILES = ["README.md", "USER_GUIDE.md", "docs/USER_GUIDE.pdf", "LICENSE.txt",
             "docs/THIRD_PARTY_NOTICES.txt", "docs/CHANGELOG.md", "CITATION.cff",
             ".github/CONTRIBUTING.md", "docs/CONTRIBUTORS.md", "ROADMAP.md"]
TOP_DIRS = ["matlab", "python", "docs"]
DOCS_AT_TOP = ("USER_GUIDE.pdf", "THIRD_PARTY_NOTICES.txt", "CHANGELOG.md", "CONTRIBUTORS.md")


def main():
    label, solver, licences = sys.argv[1], sys.argv[2], sys.argv[3]
    name = f"FODC_{VERSION}_{label}"
    stage = os.path.join("package_build", name)
    if os.path.exists("package_build"):
        shutil.rmtree("package_build")
    os.makedirs(os.path.join(stage, "bin"))

    for f in TOP_FILES:
        if os.path.exists(f):
            shutil.copy2(f, stage)
    for d in TOP_DIRS:
        shutil.copytree(d, os.path.join(stage, d),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.egg-info", "build", "dist",
                                                      *(DOCS_AT_TOP if d == "docs" else ())))
    shutil.copytree("solver_src", os.path.join(stage, "solver_src"),
                    ignore=shutil.ignore_patterns("build", "dist", ".build_venv", "__pycache__", "*.pyc", "regression"))
    shutil.copy2(os.path.join("bin", "README.txt"), os.path.join(stage, "bin"))
    bin_dir = os.path.join(stage, "bin")
    if os.path.isdir(solver):                      # PyInstaller folder: copy its contents
        for item in os.listdir(solver):
            src = os.path.join(solver, item)
            if os.path.isdir(src) and not os.path.islink(src):
                shutil.copytree(src, os.path.join(bin_dir, item), symlinks=True)
            else:
                shutil.copy2(src, bin_dir, follow_symlinks=False)
    else:                                          # the executable, plus _internal/ beside it
        shutil.copy2(solver, bin_dir)
        internal = os.path.join(os.path.dirname(os.path.abspath(solver)), "_internal")
        if os.path.isdir(internal):
            shutil.copytree(internal, os.path.join(bin_dir, "_internal"), symlinks=True)
    exe = [f for f in os.listdir(bin_dir) if f in ("FODC_Solver", "FODC_Solver.exe")]
    if not exe:
        sys.exit("make_package: no FODC_Solver executable found in " + solver)
    if not os.path.isdir(os.path.join(bin_dir, "_internal")):
        print("Note: no _internal/ folder - packaging a single-file solver.")
    if os.path.isdir(licences):
        shutil.copytree(licences, os.path.join(stage, "bin", "THIRD_PARTY_LICENSES"))

    zip_path = f"{name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(stage):
            for fn in files + [d for d in dirs if os.path.islink(os.path.join(root, d))]:
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, "package_build")
                if os.path.islink(full):           # keep symbolic links as links
                    info = zipfile.ZipInfo(arc)
                    info.create_system = 3          # Unix
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    z.writestr(info, os.readlink(full))
                else:
                    z.write(full, arc)
    print(f"Created {zip_path}")


if __name__ == "__main__":
    main()
