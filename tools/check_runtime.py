"""Explicit target-machine checks; not executed during source preparation."""
import argparse
import json
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--precision',choices=['fp32','fp16','bf16'],default='fp32')
    args = parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import torch
    from gpu_runtime import require_device,Precision
    from msrcgan.model import Generator,Discriminator
    from msrcgan.engine import generator_step,discriminator_step,save_atomic,read_checkpoint
    from msrcgan.losses import generator_loss,discriminator_loss
    from msrcgan.inference import predict
    from msrcgan.metrics import BuildingMetrics
    device = require_device(args.device)
    torch.manual_seed(27)
    g = Generator({'base_channels':4,'recurrent_steps':2,'attention_groups':3}).to(device)
    d = Discriminator({'base_channels':4,'norm_groups':2}).to(device)
    image = torch.rand(2,3,35,41,device=device)
    target = torch.randint(0,2,(2,1,35,41),device=device).float()
    valid = torch.ones_like(target)
    valid[:,:,:2,:2] = 0
    optim_g,optim_d = torch.optim.SGD(g.parameters(),lr=1e-3),torch.optim.SGD(d.parameters(),lr=1e-3)
    precision_g,precision_d = Precision(device,args.precision),Precision(device,args.precision)
    d_before = {k:v.detach().clone() for k,v in d.state_dict().items()}
    result_g = generator_step(g,d,optim_g,precision_g,(image,target,valid),{'l1_weight':100.,'clip_grad':1.},device)
    assert result_g is not None
    assert all(torch.isfinite(p.grad).all() for p in g.parameters() if p.grad is not None)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in g.parameters())
    assert all(torch.equal(v,d_before[k]) for k,v in d.state_dict().items())
    assert all(p.grad is None for p in d.parameters())
    g_before = {k:v.detach().clone() for k,v in g.state_dict().items()}
    result_d = discriminator_step(g,d,optim_d,precision_d,(image,target,valid),device,1.)
    assert result_d is not None
    assert all(torch.equal(v,g_before[k]) for k,v in g.state_dict().items())
    assert all(p.grad is None for p in g.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in d.parameters())
    g.eval()
    with torch.no_grad():
        out = g(image,return_attention=True)
        assert out['logits'].shape==(2,1,35,41) and len(out['attention'])==4
        assert all(((a>=0)&(a<=1)).all() for a in out['attention'])
        fake = d(image,out['probabilities'],valid)
        zero_valid = torch.zeros_like(valid)
        zero,_ = generator_loss(fake,out['probabilities'],target,zero_valid)
        assert zero.item()==0 and discriminator_loss(fake,fake,zero_valid).item()==0
    result = predict(g,image[0].cpu(),precision_g,32,'tile',8)
    assert result.shape==(1,35,41) and torch.isfinite(result).all()
    assert ((result>=0)&(result<=1)).all()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'roundtrip.pt'
        save_atomic({'generator':g.state_dict(),'optimizer':optim_g.state_dict(),'precision':precision_g.state()},path)
        restored = read_checkpoint(path)
        assert all(torch.equal(v.cpu(),restored['generator'][k]) for k,v in g.state_dict().items())
    meter = BuildingMetrics()
    meter.update([.9,.1,.8,.2],[1,0,0,1],[1,1,1,1])
    assert meter.results()['tp']==1 and meter.results()['fp']==1 and meter.results()['fn']==1
    print(json.dumps({'status':'passed','device':str(device),'precision':args.precision,
                      'generator_step':result_g,'discriminator_step':result_d,
                      'scope':'Compact numerical checks; no dataset or paper-result claim'},indent=2))


if __name__=='__main__':
    main()
