import sys
from pathlib import Path

# Add the project root to Python's module search path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import os,csv,argparse,yaml,torch,wandb
from models.mobilenetv2 import build_model
from training.data import make_loaders
from training.engine import run_epoch
from model_compression.quantization import quantize_model_weights, install_activation_quantization, estimate_weight_memory, observe_activations

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',default='configs/baseline.yaml');p.add_argument('--checkpoint',default='outputs/mobilenetv2_baseline_best.pt');p.add_argument('--project',default='cs6886w-assignment-2');a=p.parse_args()
 c=yaml.safe_load(open(a.config,encoding='utf-8'));device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 _,test=make_loaders(c['data_dir'],c['batch_size'],0,c['image_size']); combos=[(8,8),(8,4),(8,2),(4,8),(4,4),(4,2),(2,8),(2,4)];rows=[]
 os.makedirs('outputs/compression',exist_ok=True)
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 for wb,ab in combos:
  model=build_model(c['num_classes'],c['width_mult'],c['dropout']);model.load_state_dict(state);quantize_model_weights(model,wb);hooks,n=install_activation_quantization(model,ab);model.to(device).eval()
  loss,acc=run_epoch(model,test,device)
  for h in hooks:h.remove()
  wm=estimate_weight_memory(model,wb)
  am=observe_activations(model,test,device,ab)
  row={'weight_bits':wb,'activation_bits':ab,'test_loss':loss,'test_accuracy':acc,**wm,**am};rows.append(row);print(row)
  with wandb.init(project=a.project,name=f'w{wb}-a{ab}',config={'weight_bits':wb,'activation_bits':ab},reinit=True):
   wandb.log(row);wandb.summary['test_accuracy']=acc
 with open('outputs/compression/quantization_results.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('Saved outputs/compression/quantization_results.csv')
if __name__=='__main__':main()
