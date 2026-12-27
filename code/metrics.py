"""Common RGB metrics for native and baseline renderers."""
import numpy as np
import torch
from torch.nn import functional as F


def rgb_scores(prediction, reference, device, lpips_model):
    if prediction.shape != reference.shape or min(prediction.shape[:2]) < 32:
        raise ValueError("Metrics require matching RGB images with sides of at least 32 pixels")
    a,b=(torch.from_numpy(v).to(device).permute(2,0,1)[None].float()/255
         for v in (prediction,reference))
    mse=(a-b).double().square().mean()
    psnr=float(-10*torch.log10(mse.clamp_min(1e-12)))
    ab=torch.cat((a,b,a.square(),b.square(),a*b),dim=1).double()
    nd=torch.arange(-5,6,dtype=ab.dtype,device=device)
    window=torch.exp(-(nd.square())/(2*1.5**2))
    window=window/window.sum()
    kernel=(window[:,None]*window[None,:]).expand(ab.shape[1],1,11,11).contiguous()
    u,v,aa,bb,cross=F.conv2d(ab,kernel,groups=ab.shape[1]).chunk(5,dim=1)
    c1,c2=0.01**2,0.03**2
    similarity=((2*u*v+c1)*(2*(cross-u*v)+c2))/(
               (u.square()+v.square()+c1)*(aa+bb-u.square()-v.square()+c2))
    lp=float(lpips_model(2*a-1,2*b-1).item())
    return dict(psnr=psnr,ssim=float(similarity.mean()),lpips=lp)



class AlexLPIPS(torch.nn.Module):
    """LPIPS v0.1 AlexNet inference using the distributed calibration weights."""
    def __init__(self):
        super().__init__()
        from importlib.util import find_spec
        from pathlib import Path
        from torchvision.models import alexnet, AlexNet_Weights

        package = find_spec("lpips")
        if package is None or package.origin is None:
            raise RuntimeError("Install lpips==0.1.4 to supply official AlexNet calibration weights")
        source=Path(package.origin).parent/"weights"/"v0.1"/"alex.pth"
        filters=torch.load(source,map_location="cpu",weights_only=True)
        network=alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
        self.features=network.features[:12].requires_grad_(False).eval()
        for i in range(5):
            self.register_buffer(f"calibration_{i}",filters[f"lin{i}.model.1.weight"])
        self.register_buffer("shift",torch.tensor([-.030,-.088,-.188])[None,:,None,None])
        self.register_buffer("scale",torch.tensor([.458,.448,.450])[None,:,None,None])

    def forward(self,a,b):
        layers=(1,4,7,9,11)
        a,b=(a-self.shift)/self.scale,(b-self.shift)/self.scale
        out=0
        for layer,module in enumerate(self.features):
            a,b=module(a),module(b)
            if layer in layers:
                i=layers.index(layer)
                a_norm=a/(a.square().sum(dim=1,keepdim=True).sqrt()+1e-10)
                b_norm=b/(b.square().sum(dim=1,keepdim=True).sqrt()+1e-10)
                distance=(a_norm-b_norm).square()
                out=out+F.conv2d(distance,getattr(self,f"calibration_{i}")).mean(dim=(2,3))
        return out
