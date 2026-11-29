import torch
import torch.nn as nn

def fake_quantize(x,bits):
    if bits>=32:return x
    qmax=(1<<(bits-1))-1
    scale=x.detach().abs().amax().clamp_min(1e-8)/qmax
    dq=torch.clamp(torch.round(x/scale),-qmax,qmax)*scale
    return x+(dq-x).detach()

def quantize_model_weights(model,bits):
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m,(nn.Conv2d,nn.Linear)):
                w=m.weight.data
                if bits<32:
                    qmax=(1<<(bits-1))-1; s=w.abs().amax().clamp_min(1e-8)/qmax
                    m.weight.copy_(torch.clamp(torch.round(w/s),-qmax,qmax)*s)

def install_activation_quantization(model,bits):
    hs=[]
    def hook(mod,inp,out): return fake_quantize(out,bits) if isinstance(out,torch.Tensor) else out
    for m in model.modules():
        if isinstance(m,(nn.ReLU,nn.ReLU6,nn.Hardswish,nn.SiLU)): hs.append(m.register_forward_hook(hook))
    return hs,len(hs)

def estimate_weight_memory(model,bits):
    n=layers=0
    for m in model.modules():
        if isinstance(m,(nn.Conv2d,nn.Linear)):
            n+=m.weight.numel()+(m.bias.numel() if m.bias is not None else 0); layers+=1
    fp=n*4; payload=n*bits/8; overhead=layers*4
    return {'parameter_count':n,'fp32_weight_mb':fp/1048576,'quantized_payload_mb':payload/1048576,'scale_overhead_mb':overhead/1048576,'estimated_quantized_weight_mb':(payload+overhead)/1048576,'weight_compression_ratio':fp/(payload+overhead)}

def observe_activations(model,loader,device,bits):
    mx=0; qmx=0; count=0; hs=[]
    def hook(mod,inp,out):
        nonlocal mx,qmx,count
        if isinstance(out,torch.Tensor):
            n=out.numel(); mx=max(mx,n*4); qmx=max(qmx,(n*bits+7)//8+4); count+=1
    for m in model.modules():
        if isinstance(m,(nn.ReLU,nn.ReLU6,nn.Hardswish,nn.SiLU)): hs.append(m.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        x,_=next(iter(loader)); model(x.to(device))
    for h in hs:h.remove()
    return {'activation_layers_observed':count,'max_activation_fp32_mb':mx/1048576,'max_activation_quantized_mb':qmx/1048576,'activation_compression_ratio':mx/qmx if qmx else 0}
