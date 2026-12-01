"""Display wording: the console shows no messages about observer-parameter magnitudes."""
from __future__ import annotations
import re
from pathlib import Path

_RULES = []   # no wording substitutions are needed in V1.0


def scrub(text):
    if not isinstance(text, str) or not _RULES:
        return text
    for pat, rep in _RULES:
        text = pat.sub(rep, text)
    return text


def scrub_obj(obj):
    """Scrub string VALUES (not keys) in a JSON-like object."""
    if isinstance(obj, str):
        return scrub(obj)
    if isinstance(obj, list):
        return [scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj(v) for k, v in obj.items()}
    return obj


def scrub_text_files(folder):
    """Rewrite every *.txt report under folder with the display wording."""
    for p in Path(folder).rglob('*.txt'):
        try:
            t = p.read_text(encoding='utf-8')
            s = scrub(t)
            if s != t:
                p.write_text(s, encoding='utf-8')
        except (OSError, UnicodeDecodeError):
            pass


# --------------------------------------------------------------------------
# Console filter: no messages about the SIZE of observer parameters.
# (Text reports and JSON files keep the full diagnostics.)
# --------------------------------------------------------------------------
_HIDDEN_TAGS = ('[SCALING]', '[COEFFICIENTS]', '[FIXED-POLE SEARCH]', '[TIGHT SEARCH]',
                '[STANDARD FORM]', '[POLE OPT]', '[BALANCE]', '[REALIZATION]', '[RESIDUE]',
                '[JOINT OPTIMIZATION]', '[FIXED POLES]')
_MAGNITUDE = re.compile(r'(?i)log10|max\s*\||\bcoefficient|\bfloor\b|limit \d|< ?\d{3,}')
_POLE_LINE = re.compile(r'^\[POLE SELECTION\] (.*?) \(slowest pole ([^)]*)\): (.*?)\((\d+(?:\.\d+)?) s\)\s*$')


def console_line(line):
    """Return the console version of one output line, or None to hide it."""
    s = line.strip()
    if not s:
        return line
    if s.startswith('[POLE SELECTION]'):
        if 'selecting poles' in s:
            m = re.search(r'slowest pole \|Re\| >= ([^)]*)\)', s)
            return ('[POLE SELECTION] Selecting the observer poles for this run (least change from the '
                    'nominal poles' + (f'; slowest pole |Re| >= {m.group(1)}' if m else '') + ')\n')
        if 'best observer found' in s:
            return line
        m2 = re.match(r'^\[POLE SELECTION\] (.*?) \(slowest pole ([^)]*)\): (\w+); second pass \((\d+(?:\.\d+)?) s\)', s)
        if m2:
            label, slow, status, secs = m2.groups()
            verdict = 'selected' if status.startswith('ACCEPTED') else 'not selected'
            return f'[POLE SELECTION] {label} (slowest pole {slow}): {verdict}, second pass ({secs} s)\n'
        m = _POLE_LINE.match(s)
        if m:
            label, slow, status, secs = m.groups()
            verdict = 'selected' if status.startswith('ACCEPTED') else 'not selected'
            return f'[POLE SELECTION] {label} (slowest pole {slow}): {verdict} ({secs} s)\n'
        return None
    if s.startswith(_HIDDEN_TAGS) or _MAGNITUDE.search(s):
        return None
    return line


class ScrubbedStream:
    """Console stream: display wording + hides parameter-magnitude messages (line buffered)."""
    def __init__(self, stream, filter_lines=True):
        self.stream = stream
        self.filter_lines = filter_lines
        self._buf = ''

    def _emit(self, line):
        out = console_line(line) if self.filter_lines else line
        if out is None:
            if not getattr(self, '_announced', False):
                self._announced = True
                self.stream.write('[DESIGN] Optimizing the observer parameters '
                                  '(this can take several minutes)...\n')
            return
        if line.lstrip().startswith(('[CUSTOM POLES] Minimum', '[ORDER]')):
            self._announced = False          # a new design stage announces itself again
        self.stream.write(scrub(out))

    def write(self, text):
        self._buf += text
        while '\n' in self._buf:
            line, self._buf = self._buf.split('\n', 1)
            self._emit(line + '\n')
        return len(text)

    def flush(self):
        # emit a pending partial line unless it belongs to a hidden message
        if self._buf and not self._buf.lstrip().startswith(_HIDDEN_TAGS + ('[POLE SELECTION]',)):
            self.stream.write(scrub(self._buf))
            self._buf = ''
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)
