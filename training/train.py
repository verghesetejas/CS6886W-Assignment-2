import argparse,yaml,random,os,json
import numpy as np, torch, wandb
from models.mobilenetv2 import build_model
from training.data import make_loaders
from training.engine import run_epoch

def main():
 p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/baseline.yaml'); p.add_argument('--epochs',type=int); p.add_argument('--batch-size',type=int); p.add_argument('--lr',type=float); p.add_argument('--optimizer',choices=['sgd','adam']); a=p.parse_args()
 c=yaml.safe_load(open(a.config,encoding='utf-8'))
 if a.epochs:c['epochs']=a.epochs
 if a.batch_size:c['batch_size']=a.batch_size
 if a.lr:c['learning_rate']=a.lr
 if a.optimizer:c['optimizer']=a.optimizer
 s=c['seed']; random.seed(s); np.random.seed(s); torch.manual_seed(s)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
 d=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); tr,te=make_loaders(c['data_dir'],c['batch_size'],c['num_workers'],c['image_size'])
 m=build_model(c['num_classes'],c['width_mult'],c['dropout']).to(d)
 if c['optimizer']=='adam':o=torch.optim.Adam(m.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
 else:o=torch.optim.SGD(m.parameters(),lr=c['learning_rate'],momentum=c['momentum'],weight_decay=c['weight_decay'],nesterov=True)
 sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=c['epochs']); use=c.get('wandb',{}).get('enabled',True)
 if use:wandb.init(project=c['wandb']['project'],entity=c['wandb'].get('entity'),config=c,name='mobilenetv2-fp32-baseline')
 os.makedirs(c['output_dir'],exist_ok=True); best=0.; hist=[]
 for ep in range(1,c['epochs']+1):
  tl,ta=run_epoch(m,tr,d,o); vl,va=run_epoch(m,te,d); sch.step(); row={'epoch':ep,'train_loss':tl,'train_accuracy':ta,'val_loss':vl,'val_accuracy':va,'lr':o.param_groups[0]['lr']}; hist.append(row); print(row)
  if use:wandb.log(row)
  if va>best:best=va; torch.save(m.state_dict(),os.path.join(c['output_dir'],'mobilenetv2_baseline_best.pt'))
 json.dump(hist,open(os.path.join(c['output_dir'],'baseline_history.json'),'w'),indent=2); print('Best accuracy:',best)
 if use:wandb.summary['best_accuracy']=best; wandb.finish()
if __name__=='__main__':main()
