"""Small meaningful architecture checks, runnable in the scientific environment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pepbd_composition_control as c
import torch
from torch import nn

def main():
    torch.set_num_threads(1)
    names=['ESM','composition_same_body','composition_capacity_control']
    counts={n:sum(p.numel() for p in c.make_model(n).parameters()) for n in names}
    assert counts=={'ESM':18145,'composition_same_body':3361,'composition_capacity_control':18136},counts
    a='WARMEFSLWWIQ';b='WWFWMLIRAQSE'
    x=torch.tensor([[c.fractions(a,'ADEFGHIKLMNQRSTVWY')],[c.fractions(b,'ADEFGHIKLMNQRSTVWY')]])
    assert torch.equal(x[0],x[1])
    for name in names[1:]:
        model=c.make_model(name).eval()
        y=model(x,torch.tensor([2,2]))
        torch.testing.assert_close(y[0],y[1],rtol=0,atol=0)
    assert isinstance(c.make_model(names[2]).projection[1],nn.ReLU)
    print('PASS parameter counts, nonlinear capacity, permutation invariance',counts)

if __name__=='__main__':main()
