"""Check when the qeval tail is determined by the serialized head words."""
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from released_readers import qeval
from pytorch_head import packet

def run():
    base = HERE.parents[2].parent
    torch, api = qeval(base / "prospective-corpus/qeval-source.py")
    c = float(np.float32(math.log(0.996/128)))
    pairs = {}
    residuals = []
    for dtype in (torch.float64, torch.float32):
        words = []
        for shift in (-1.e-7, 1.e-7):
            value = c + shift
            lp = torch.tensor([value]*128 + [math.log1p(-128*math.exp(value))], dtype=torch.float64)
            residuals.append(abs(float(lp.logsumexp(0))))
            words.append(packet(api["topk_of"], lp.to(dtype)))
        assert all(len(w) == 1540 for w in words)
        pairs[str(dtype)] = dict(same_head=words[0][:1536]==words[1][:1536],
                                 tail_words_le=[w[-4:].hex() for w in words],
                                 same_record=words[0]==words[1])
    assert max(residuals)<2.e-15
    assert pairs["torch.float64"]["same_head"] and not pairs["torch.float64"]["same_record"]
    assert pairs["torch.float32"]["same_record"]
    return dict(torch=str(torch.__version__),maximum_real_normalization_residual=max(residuals),results=pairs)

if __name__=="__main__":
    print(json.dumps(run(), indent=2))
