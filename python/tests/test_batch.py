"""parse_matrix, load_system and run_batch (resumable batch runs, as in the Colab notebook)."""
import csv
import json
import zipfile

import pytest

import fodc
import fodc._batch as batch
from conftest import solver

LUEN = dict(A='[0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0; 0 0 0 0 1; -1 -2 -3 -2 -1]',
            B='[0; 0; 0; 0; 1]', C='[1 0 0 0 0]', L='[0 0 1 0 0]')
NOT_FO = dict(A=[[-1, 0], [0, -2]], B=[[1], [1]], C=[[1, 0]], L=[[0, 1]])
SMALL = dict(A=[[-1, 1, 0], [0, -2, 1], [1, 0, -3]], B=[[1], [0], [0]], C=[[1, 0, 0]],
             L=[[0, '1/2', 0]])


def test_parse_matrix_forms():
    assert fodc.parse_matrix('[1 2; -1/3 0.25]') == [['1', '2'], ['-1/3', '0.25']]
    assert fodc.parse_matrix('1, 2\n 3  4 ') == [['1', '2'], ['3', '4']]
    assert fodc.parse_matrix('[1e-3 +2 .5]') == [['1e-3', '+2', '.5']]
    assert fodc.parse_matrix('[5]') == [['5']]


@pytest.mark.parametrize('text, msg', [('[1 - 2]', 'write "-2"'), ('[1 2; 3]', 'different lengths'),
                                       ('[1 x]', '"x" is not a number'), ('  ', 'empty'),
                                       ('[1 2', 'closing'), ('[1/0.5]', 'not a number')])
def test_parse_matrix_errors(text, msg):
    with pytest.raises(ValueError, match=msg):
        fodc.parse_matrix(text, 'A')


def test_parsed_text_is_used_exactly():
    _, used, rep = fodc.encode_system(*(fodc.parse_matrix(LUEN[k]) for k in 'ABC'),
                                      fodc.parse_matrix('[0 0 1/3 0 0]'))
    from fractions import Fraction as F
    assert used['L'][0][2] == F(1, 3) and rep['entries_changed'] == 0


def test_load_system_json_and_mat(tmp_path):
    (tmp_path / 'a.json').write_text(json.dumps(LUEN))
    (tmp_path / 'b.json').write_text(json.dumps({k.lower(): v for k, v in SMALL.items()}))
    a, b = fodc.load_system(tmp_path / 'a.json'), fodc.load_system(tmp_path / 'b.json')
    assert a['A'][4] == ['-1', '-2', '-3', '-2', '-1'] and b['L'] == [[0, '1/2', 0]]
    sio = pytest.importorskip('scipy.io')
    sio.savemat(tmp_path / 'c.mat', {'A': [[-1.0, 1], [0, -2]], 'B': [[1.0], [0]], 'C': [[1.0, 0]],
                                     'L': [[0.25, 1]]})
    c = fodc.load_system(tmp_path / 'c.mat')
    assert c['L'] == [[0.25, 1.0]] and c['A'][1] == [0.0, -2.0]
    (tmp_path / 'd.json').write_text(json.dumps({'A': [[1]]}))
    with pytest.raises(KeyError, match='no matrix "B"'):
        fodc.load_system(tmp_path / 'd.json')


def test_find_systems_folder_and_zip(tmp_path):
    d = tmp_path / 'in'
    (d / 'sub').mkdir(parents=True)
    for name in ('s2.json', 's1.json', 'sub/s3.mat', 'notes.txt', '.hidden.json', '_x.json'):
        (d / name).write_text('{}')
    assert [f.name for f in fodc.find_systems(d)] == ['s1.json', 's2.json', 's3.mat']
    z = tmp_path / 'in.zip'
    with zipfile.ZipFile(z, 'w') as zf:
        zf.write(d / 's1.json', 'cases/s1.json')
        zf.write(d / 's2.json', '__MACOSX/cases/._s2.json')
    assert [f.name for f in fodc.find_systems(z, workdir=tmp_path / 'x')] == ['s1.json']


def _rows(path):
    with open(path / 'results.csv', newline='') as fh:
        return list(csv.DictReader(fh))


@solver
def test_run_batch_and_resume(tmp_path, capsys):
    src, out = tmp_path / 'cases', tmp_path / 'out'
    src.mkdir()
    (src / 'luen.json').write_text(json.dumps(LUEN))
    (src / 'nfo.json').write_text(json.dumps(NOT_FO))
    (src / 'broken.json').write_text('{"A": [[1]]}')
    rows = fodc.run_batch(src, out)
    by = {r['system']: r for r in rows}
    assert by['luen']['q_min'] == 4 and by['luen']['audit'] == 'PASS'
    assert by['luen']['proved_minimum'] == 'YES' and by['luen']['checks_pass'] == 'YES'
    assert by['luen']['q_LB'] == 4 and by['luen']['n'] == 5
    assert by['nfo']['status'] == 'NOT_FUNCTIONALLY_OBSERVABLE'
    assert by['broken']['status'] == 'BAD_FILE'
    reply = json.loads((out / 'observers' / 'luen.json').read_text())
    assert reply['status'] == 'OK' and reply['minimum']['q'] == 4
    assert len(_rows(out)) == 3 and 'Done: 3 systems' in capsys.readouterr().out

    (src / 'small.json').write_text(json.dumps(SMALL))       # resume: only the new one runs
    rows = fodc.run_batch(src, out)
    assert len(rows) == 4 and len(_rows(out)) == 4
    assert {r['system']: r for r in rows}['luen']['q_min'] == 4       # typed after reload too
    assert '3 already done' in capsys.readouterr().out
    rows = fodc.run_batch(src, out, resume=False, display=False)   # start again
    assert len(_rows(out)) == 4


@solver
def test_run_batch_interrupted_then_continued(tmp_path, monkeypatch):
    src, out = tmp_path / 'cases', tmp_path / 'out'
    src.mkdir()
    for i in range(3):
        (src / f'c{i}.json').write_text(json.dumps(LUEN))
    real, calls = batch.design, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(batch, 'design', flaky)
    fodc.run_batch(src, out, display=False)
    assert [r['system'] for r in _rows(out)] == ['c0']           # c1 interrupted, not recorded
    monkeypatch.setattr(batch, 'design', real)
    fodc.run_batch(src, out, display=False)
    assert [r['system'] for r in _rows(out)] == ['c0', 'c1', 'c2']


@solver
def test_run_batch_recovers_from_empty_or_headerless_csv(tmp_path):
    src, out = tmp_path / 'cases', tmp_path / 'out'
    src.mkdir()
    out.mkdir()
    (src / 'luen.json').write_text(json.dumps(LUEN))
    (out / 'results.csv').write_text('')                      # killed before anything was saved
    fodc.run_batch(src, out, display=False)
    rows = _rows(out)
    assert [r['system'] for r in rows] == ['luen'] and rows[0]['q_min'] == '4'
