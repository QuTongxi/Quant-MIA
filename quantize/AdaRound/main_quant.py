import torch
import torch.nn as nn
import os
import argparse
import sys
dir = os.path.dirname(__file__)
sys.path.append(os.path.join(dir, '../../..', 'utils'))
sys.path.append(os.path.join(dir, '../../..', 'utils'))
from .quantizer import QuantModule
from .adaround import layer_reconstruction
from utils.loader import DatasetLoader
from utils.modelutils import load_model, save_quant_model, model_manager
from utils.evaluate import get_acc
from lira import inference_and_score
from tqdm import tqdm

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def replace_with_quant_modules(model, weight_quant_params, act_quant_params):
    for name, module in model.named_children():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            quant_module = QuantModule(
                org_module=module,
                weight_quant_params=weight_quant_params,
                act_quant_params=act_quant_params
            )
            setattr(model, name, quant_module)
        elif isinstance(module, nn.Sequential):
            replace_with_quant_modules(module, weight_quant_params, act_quant_params)
        elif isinstance(module, nn.Module):
            replace_with_quant_modules(module, weight_quant_params, act_quant_params)
            
def set_last_layer(model, bit=8):
    module_list = []
    for m in model.modules():
        if isinstance(m, QuantModule):
            module_list += [m]    
    module_list[-1].weight_quantizer.bitwidth_refactor(bit)
    
def find_modules(model, wq_params, aq_params):
    for name, module in model.named_children():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            quant_module = QuantModule(
                org_module=module,
                weight_quant_params=wq_params,
                act_quant_params=aq_params
            )
            setattr(model, name, quant_module)
        elif isinstance(module, nn.Sequential):
            find_modules(module, wq_params, aq_params)
        elif isinstance(module, nn.Module):
            find_modules(module, wq_params, aq_params)  
            
def get_train_samples(train_loader):
        train_data = []
        for batch in train_loader:
            train_data.append(batch[0])
        return torch.cat(train_data, dim=0)[:]
    

def main_AdaRound(args, key_dict=None):
    args = argparse.Namespace(**args)
    model = load_model(args.legend)
    model = model.to(DEVICE)
    dsloader = DatasetLoader(args.seed, args.legend, args.root)
    cali_loader = dsloader.load_with_keepfile(True, args.n_samples, args.batch_size, args.keep_file)
    test_loader = dsloader.load_with_keepfile(False, batch_size=args.batch_size)
    
    tqdm.write(f'Accuracy before quantization: {get_acc(model, test_loader):.4f}')
    
    find_modules(
        model,
        wq_params={'n_bits': args.wbits, 'channel_wise': True, 'scale_method': 'mse', "symmetric": not args.asym},
        aq_params={'n_bits': 8, 'channel_wise': False, 'scale_method': 'mse', 'leaf_param': False}
        )
    if args.set_last_layer is not None:
        tqdm.write(f'set last layer to {args.set_last_layer}')
        set_last_layer(model, args.set_last_layer)
        
    for module in model.modules():
        if isinstance(module, QuantModule):
            module.set_quant_state(weight_quant=True, act_quant=False)    
    
    tqdm.write(f'Accuracy before AdaRound: {get_acc(model, test_loader):.4f}')
    
    cali_data = get_train_samples(cali_loader)

    with torch.no_grad():
        for inputs, _ in cali_loader:
            inputs = inputs.to(DEVICE)
            _ = model(inputs)

    for name, module in model.named_modules():
        if isinstance(module, QuantModule):
            if module.ignore_reconstruction is True:
                tqdm.write('Ignore reconstruction of layer {}'.format(name))
                continue
            else:
                tqdm.write('Reconstruction for layer {}'.format(name))
                layer_reconstruction(model, module, cali_data)    

    model.eval()
    for module in model.modules():
        if isinstance(module, QuantModule):
            module.set_quant_state(weight_quant=True, act_quant=False)
            
    accu = get_acc(model, test_loader)
    tqdm.write(f'Accuracy after AdaRound: {accu:.4f}')
    
    save_quant_model(model, 'AdaRound', args, key_dict)
    
    dir = model_manager.get_quantized_models()[-1]
    train_loader = DatasetLoader(args.seed, args.legend, args.root).load_with_keepfile(True)
    inference_and_score(args.legend, args.root, dir, args.n_queries, train_loader, model)
    return accu
    