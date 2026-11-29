import torch
import torch.nn as nn

def run_epoch(model,loader,device,optimizer=None):
    train=optimizer is not None; model.train(train); criterion=nn.CrossEntropyLoss(); loss_sum=0.; correct=total=0
    with (torch.enable_grad() if train else torch.no_grad()):
        for x,y in loader:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
            if train: optimizer.zero_grad(set_to_none=True)
            logits=model(x); loss=criterion(logits,y)
            if train: loss.backward(); optimizer.step()
            loss_sum+=loss.item()*y.size(0); correct+=(logits.argmax(1)==y).sum().item(); total+=y.size(0)
    return loss_sum/total,100.*correct/total
