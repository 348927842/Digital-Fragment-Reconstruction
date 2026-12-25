"""Train on candidate seam strips prepared by multi.py, including no-match anchors."""
import numpy as np
import torch
from torch import nn
from backend.network import seam_backbone

def device(choice):
    from backend.devices import enabled
    d='cuda' if enabled('cnn',choice) else 'cpu'
    print('device',d,torch.cuda.get_device_name(0) if d=='cuda' else ('CPU fallback' if choice=='auto' else 'CPU'),flush=True)
    return torch.device(d)

class Seam(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=seam_backbone()
    def forward(self,x):
        # Fold both sides onto the seam so filters observe paired interior samples.
        diff=(x[:,:,:8].flip([2])-x[:,:,8:]).abs()
        return self.net(diff).flatten()+3-35*diff[:,:,:2].mean((1,2,3))

def tensor(p,d):
    return torch.as_tensor(np.stack(p),device=d).permute(0,3,1,2).float()/255

