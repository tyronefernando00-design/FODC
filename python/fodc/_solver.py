"""Locating and running FODC Solver (the same executable that FODC.m uses)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

__all__ = ['find_solver', 'run_solver', 'set_solver', 'FODCError', 'NotFunctionallyObservable',
           'SolverNotFound']

PROTOCOL = 'FODC-MATLAB-1.0'      # historical name; the protocol is shared by MATLAB and Python
_EXE = 'FODC_Solver.exe' if os.name == 'nt' else 'FODC_Solver'
_OLD_EXE = 'FODC_Engine.exe' if os.name == 'nt' else 'FODC_Engine'


class FODCError(RuntimeError):
    """FODC Solver stopped without a result.  ``code`` is the solver's reason, e.g.
    BAD_INPUT, NOT_FUNCTIONALLY_OBSERVABLE, BAD_POLES, RESOURCE_LIMIT; ``reply`` is the
    solver's full JSON reply (or None)."""

    def __init__(self, code, message, reply=None):
        super().__init__(f'FODC {code}: {message}')
        self.code = code
        self.message = message
        self.reply = reply


class NotFunctionallyObservable(FODCError):
    """z = L x is not functionally observable from (A, C): no observer of any order exists."""


class SolverNotFound(FODCError):
    """FODC Solver (the executable or the solver source) could not be found."""


_DEFAULT = {'executable': None, 'solver_script': None, 'python': None}


def set_solver(executable=None, solver_script=None, python=None):
    """Set the FODC Solver used by later calls in this Python session (instead of passing
    executable=... each time).  Call set_solver() to go back to the automatic search."""
    _DEFAULT.update(executable=executable, solver_script=solver_script, python=python)
    if executable or solver_script:
        find_solver()            # check now, so a wrong path is reported immediately


def _package_root():
    # <root>/python/fodc/_solver.py  ->  <root>
    return Path(__file__).resolve().parents[2]


def find_solver(executable=None, solver_script=None, python=None):
    """Return the command (list of strings) that runs FODC Solver.

    Search order: the arguments, or what fodc.set_solver set; ``solver_script`` (run the solver source with ``python``, default the
    current interpreter); ``executable``; the environment variables FODC_SOLVER and
    FODC_SOLVER_SCRIPT; ``bin/FODC_Solver`` of the FODC package or repository that
    contains this Python package; ``FODC_Solver`` on the PATH; finally the solver source
    ``solver_src/fodc_engine.py`` of the repository."""
    if not (executable or solver_script) and (_DEFAULT['executable'] or _DEFAULT['solver_script']):
        executable, solver_script = _DEFAULT['executable'], _DEFAULT['solver_script']
        python = python or _DEFAULT['python']
    py = python or sys.executable
    if solver_script:
        script = Path(solver_script).expanduser()
        if not script.is_file():
            raise SolverNotFound('SOLVER_MISSING', f'Solver script not found: {script}')
        return [str(py), str(script)]
    candidates = []
    if executable:
        exe = Path(executable).expanduser()
        if not exe.is_file():
            raise SolverNotFound('SOLVER_MISSING', f'FODC Solver not found: {exe}')
        return [str(exe)]
    for var in ('FODC_SOLVER', 'FODC_ENGINE'):
        if os.environ.get(var):
            exe = Path(os.environ[var]).expanduser()
            if not exe.is_file():
                raise SolverNotFound('SOLVER_MISSING', f'{var} points to a missing file: {exe}')
            return [str(exe)]
    if os.environ.get('FODC_SOLVER_SCRIPT'):
        return find_solver(solver_script=os.environ['FODC_SOLVER_SCRIPT'], python=py)
    root = _package_root()
    here = Path(__file__).resolve().parent
    candidates = [root / 'bin' / _EXE, here / 'bin' / _EXE, root / 'bin' / _OLD_EXE]
    for c in candidates:
        if c.is_file():
            return [str(c)]
    on_path = shutil.which('FODC_Solver')
    if on_path:
        return [on_path]
    script = root / 'solver_src' / 'fodc_engine.py'
    if script.is_file():
        return [str(py), str(script)]
    raise SolverNotFound('SOLVER_MISSING',
                         'FODC Solver not found. Put FODC_Solver in the bin folder of the FODC '
                         'package, set the environment variable FODC_SOLVER, or pass '
                         'executable=... (or solver_script=... for the solver source).')


def run_solver(request, work, command, verbose=True):
    """Write the request, run FODC Solver, and return its reply (a dict).

    Raises FODCError (or NotFunctionallyObservable) when the solver stops without a
    result, exactly where FODC.m raises an error."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    req_file = work / 'matlab_request.json'
    resp_file = work / 'matlab_response.json'
    req_file.write_text(json.dumps(request), encoding='utf-8')
    if resp_file.exists():
        resp_file.unlink()
    cmd = list(command) + ['--request', str(req_file), '--response', str(resp_file)]
    if verbose:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, errors='replace')
        captured = []
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            captured.append(line)
        proc.wait()
        output = ''.join(captured)
        code = proc.returncode
    else:
        done = subprocess.run(cmd, capture_output=True, text=True, errors='replace')
        output = done.stdout + done.stderr
        code = done.returncode
    if not resp_file.is_file():
        raise FODCError('SOLVER_FAILED', f'FODC Solver wrote no reply (exit code {code}):\n{output[-4000:]}')
    reply = json.loads(resp_file.read_text(encoding='utf-8'))
    if reply.get('status') != 'OK':
        c = str(reply.get('code', 'FAILED'))
        msg = str(reply.get('message', ''))
        cls = NotFunctionallyObservable if 'NOT_FUNCTIONALLY_OBSERVABLE' in (c + msg) else FODCError
        raise cls(c, msg, reply)
    return reply
