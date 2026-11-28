"""Read-only comparison of completed Loop 2 gate inputs against Loop 1."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def main():
    old_h7 = read('work/diag/loop1_calib_A.json')
    old_unl = read('work/loop1/unl40_A.json')
    old_free = read('work/loop1/free_A.json')
    results = {}
    for path in sorted(Path('work/loop2_31').glob('gates_C*.json')):
        name = path.stem.removeprefix('gates_')
        h7 = read(f'work/diag/loop2_31_calib_{name}.json')
        unl = read(f'work/loop2_31/unl40_{name}.json')
        free = read(f'work/loop2_31/free_{name}.json')
        for key in ('windows_file', 'windows', 'bg', 'pseudo_all', 'base', 'bootstrap'):
            assert h7[key] == old_h7[key], (name, key)
        assert h7['per_window']['submission_v5'] == old_h7['per_window']['submission_v5']
        assert unl['windows'] == old_unl['windows']
        assert unl['scores']['submission_v5'] == old_unl['scores']['submission_v5']
        for key in ('horizon', 'threshold'):
            assert free[key] == old_free[key]
        identities = lambda j: [(r['e'], r['id'], r['heldout']) for r in j['rows']]
        assert identities(free) == identities(old_free)
        results[name] = dict(h7_baseline_exact=True, h7_windows_and_bootstrap_exact=True,
                             unl40_baseline_and_windows_exact=True, free50_inputs_exact=True)
    selected = Path('work/loop2_31/selected.txt')
    if selected.exists():
        stage = Path('work/loop2_31') / ('stage_' + selected.read_text().strip())
        assert Path('cand_L2/manifest.json').read_bytes() == (stage/'manifest.json').read_bytes()
        for path in (stage/'graphs').glob('*.onnx'):
            assert path.read_bytes() == (Path('cand_L2/graphs')/path.name).read_bytes()
        results['final_artifact'] = dict(stage_exact=True, predict_sha256=hashlib.sha256(
            Path('cand_L2/graphs/predict_step.onnx').read_bytes()).hexdigest())
    Path('work/loop2_31/gate_invariance.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
