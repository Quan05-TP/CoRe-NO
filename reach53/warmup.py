"""Single fixed-size unscored hardware warm-up, separate from timed trials."""
import torch


def prime(name,data,seed,factory,loss_fn,lr):
    torch.manual_seed(seed)
    model=factory(name).to(data.device).train()
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.013,betas=(.9,.98),
                           fused=data.device.type=="cuda")
    count=min(32,len(data)//128)
    assert count
    for b in range(count):
        opt.zero_grad(set_to_none=True)
        val=loss_fn(model,data[128*b:128*(b+1)],.36)
        val.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
    if data.device.type=="cuda":torch.cuda.synchronize()
    assert torch.isfinite(val)
