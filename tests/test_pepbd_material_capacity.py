"""Check capacity selection does not depend on the previously inspected test labels."""
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_old_test_labels_cannot_change_capacity_training_arrays():
    python = Path('D:/moringa-venv/Scripts/python.exe')
    if not python.exists():
        pytest.skip('Optional isolated scientific runtime unavailable')
    code = '''import sys, copy, json
from pathlib import Path
sys.path.insert(0, 'tools')
import numpy as np
from pepbd_material_capacity import prepare, metrics
source=Path('outputs/pepbd_delta_pilot/run01')
data=json.loads((source/'inputs.json').read_text(encoding='utf-8'))
changed=copy.deepcopy(data)
for row in changed['records']:
 if row['split']=='test': row['target']=float('nan')
for pair in changed['pairs']:
 if pair['split']=='test': pair['a']='POISON';pair['b']='POISON'
a=prepare(source,data);b=prepare(source,changed)
for i in range(2,6): np.testing.assert_array_equal(a[i],b[i])
assert a[0]==b[0] and len(a[0])==913
for s in ('train','val'):
 np.testing.assert_array_equal(a[6][s],b[6][s])
 np.testing.assert_array_equal(a[7][s],b[7][s])
assert all(r['split']!='test' for r in a[0])
run=Path('outputs/pepbd_material_capacity/run01')
results=json.loads((run/'results.json').read_text(encoding='utf-8'))
pred=np.load(run/'predictions.npz')
val=a[6]['val'];m=a[3][val];y=a[4][val]
for dim in (4,8,16):
 p=pred[f'dim{dim}'].mean(0)[val]
 e=np.abs(p-y)
 h=np.minimum(e,1.)**2/2+np.maximum(e-1.,0.)
 independent=float(np.mean([h[m==i].mean() for i in range(4)]))
 assert abs(independent-results['validation'][f'dim{dim}']['Huber'])<1e-6
 assert pred[f'dim{dim}'].shape==(3,913)
loss={d:results['validation'][f'dim{d}']['Huber'] for d in (4,8,16)}
assert results['selected_dimension']==min(d for d in loss if loss[d]<=min(loss.values())+.0001)
'''
    result = subprocess.run([str(python), '-B', '-c', code], cwd=ROOT,
                            capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr
