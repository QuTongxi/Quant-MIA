import torch.nn as nn
import torch
from torchvision import models
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm

class ModelManager:
    def __init__(self):
        self.target = None
        self.target_id = None
        self.quant_models = []
        self.keep_file = None
        self.target_params = None
        self.quant_params = {}
        
    def _prepare(self, legend):
        self.legend = legend

    def set_target(self, path_to_target, target_id, key_dict=None):
        self.target = str(path_to_target)
        self.keep_file = path_to_target.replace('.pt', '.npy')
        self.target_id = target_id
        self.target_params = str(key_dict) if key_dict is not None else None     

    def add_quant_model(self, path_to_quant, key_dict):
        if path_to_quant in self.quant_models:
            self.quant_models.remove(path_to_quant)
            tqdm.write('Warning: saving one model twice! Ignore this warning when applying batchnorm tuning!')
        self.quant_models.append(path_to_quant)
        self.quant_params[path_to_quant] = str(key_dict)
        
    def get_target(self):
        if self.target is not None:
            return self.target, self.target_id
        else:
            path = os.path.dirname(__file__) + f'/../experiments/models/{self.legend}'
            dir = Path(path)
            subdirs = [d for d in dir.iterdir() if d.is_file() and d.suffix == '.pt']
            model_file = max(subdirs, key=lambda d: d.name)

            self.target = str(model_file)
            self.target_id = Path(model_file).stem
            self.keep_file = str(self.target).replace('.pt', '.npy')
            
            import json
            with open('accuracy.json', 'r') as f:
                data = json.load(f)
                flag = False
                for key_param, value in data.items():
                    if 'target model' in key_param:
                        for id in value.keys():
                            if id == self.target_id:
                                self.target_params = key_param
                                flag = True
                                break
                    if flag: break
                            
            tqdm.write(f'auto find target model, get {self.target_id}')  
                              
                    
            return self.target, self.target_id
        
    def get_quantized_models(self):
        return self.quant_models
    
    def get_keep_file(self):
        return self.keep_file
    
    def get_target_params(self):
        return self.target_params
    
    def get_quant_params(self):
        return self.quant_params
    
    def __str__(self):
        return str(self.target_id)
    def __repr__(self):
        return str(self.target_id)

model_manager = ModelManager()

def load_empty_model(legend):
    nclass_dict = {
        'cifar100' : 100,
        'cifar10' : 10,
        'TinyImageNet' : 200
    }
    model = models.resnet18(weights=None, num_classes=nclass_dict[legend])
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.eval()
    return model

def load_model(legend, root=""):
    model = load_empty_model(legend=legend)
    if root == "":
        root = model_manager.get_target()[0]
        tqdm.write(f'auto loading model from {root}')
    else:
        tqdm.write(f'loading model from {root}')    
        
    model.load_state_dict(torch.load(root, weights_only=True))
    model.eval()
    return model

def save_quant_model(model, method, args, key_dict=None):
    save_name = model_manager.get_target()[1] + f'_W{args.wbits}A{args.abits}.pt'
    save_path = os.path.dirname(__file__)+ f'/../experiments/quantized_models/{method}/{save_name}'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    model_manager.add_quant_model(save_path, key_dict)
    
def save_target_model(model, args, keep_bool=None, key_dict=None):
    if args.n_shadows is not None:
        savedir = os.path.join(f"./experiments/shadows-{args.legend}", str(args.shadow_id))
    else:
        savedir = f"./experiments/models/{args.legend}"
        model_manager.set_target(savedir + f"/{args.id}.pt", args.id, key_dict)
    os.makedirs(savedir, exist_ok=True)
    torch.save(model.state_dict(), savedir + f"/{args.id}.pt")
    if keep_bool is not None: 
        np.save(savedir + f"/{args.id}.npy", keep_bool) 
        
