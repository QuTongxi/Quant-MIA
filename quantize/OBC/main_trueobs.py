import argparse
import copy
import os
import torch
import torch.nn as nn
from .quant import *
from .trueobs import *

import sys
dir = os.path.dirname(__file__)
sys.path.append(os.path.join(dir, '../../..', 'utils'))
sys.path.append(os.path.join(dir, '../../..', 'lira'))
from utils.loader import DatasetLoader
from utils.modelutils import load_model, save_quant_model, model_manager
from utils.evaluate import get_acc
from lira.prepare import inference_and_score

from tqdm import tqdm

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def run(model, batch, loss=False, retmoved=False):
    dev = next(iter(model.parameters())).device
    if retmoved:
        return (batch[0].to(dev), batch[1].to(dev))
    out = model(batch[0].to(dev))
    if loss:
        return nn.functional.cross_entropy(out, batch[1].to(dev)).item() * batch[0].shape[0]
    return out

def find_layers(module, layers=[nn.Conv2d, nn.Linear, ActQuantWrapper], name=''):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res

def main_OBC(args, key_dict=None):
    args = argparse.Namespace(**args)
    dtloader = DatasetLoader(args.seed, args.legend, args.root)
    cali_loader = dtloader.load_with_keepfile(True, args.n_samples, args.batch_size, args.keep_file)
    test_loader = dtloader.load_with_keepfile(False, batch_size=args.batch_size)

    modelp = load_model(args.legend)
    modelp = modelp.to(DEVICE)
    modeld = copy.deepcopy(modelp)
    modeld = modeld.to(DEVICE)
    
    tqdm.write(f'Accuracy before quantization: {get_acc(modelp, test_loader):.4f}')
    
    if args.aquant:
        add_actquant(modelp)
        
    layersp = find_layers(modelp)
    layersd = find_layers(modeld)

    trueobs = {}
    for name in layersp:
        layer = layersp[name]
        if isinstance(layer, ActQuantWrapper):
            layer = layer.module
        trueobs[name] = TrueOBS(layer, rel_damp=args.rel_damp)
        if args.aquant:
            layersp[name].quantizer.configure(
                args.abits, sym=args.actsym, mse=not args.aminmax
            )
        if args.wquant:
            if 'fc' in name and (args.set_last_layer is not None):
                tqdm.write(f'Setting the last layer to {args.set_last_layer}-bit')
                trueobs[name].quantizer = Quantizer()
                trueobs[name].quantizer.configure(
                    args.set_last_layer, perchannel=not args.wperweight, sym=not args.wasym, mse=not args.wminmax
                )
            else:
                trueobs[name].quantizer = Quantizer()
                trueobs[name].quantizer.configure(
                    args.wbits, perchannel=not args.wperweight, sym=not args.wasym, mse=not args.wminmax
                )

    if args.wquant:
        cache = {}
        def add_batch(name):
            def tmp(layer, inp, out):
                trueobs[name].add_batch(inp[0].data, out.data)
            return tmp
        handles = []
        for name in trueobs:
            handles.append(layersd[name].register_forward_hook(add_batch(name)))
        for i in range(args.nrounds):
            for j, batch in enumerate(cali_loader):
                tqdm.write(f'{i}, {j}')
                with torch.no_grad():
                    run(modeld, batch)
        for h in handles:
            h.remove()
        for name in trueobs:
            tqdm.write(name)
            trueobs[name].quantize()
            trueobs[name].free()


    if args.aquant:
        tqdm.write('Quantizing activations ...')
        def init_actquant(name):
            def tmp(layer, inp, out):
                layersp[name].quantizer.find_params(inp[0].data)
            return tmp
        handles = []
        for name in layersd:
            handles.append(layersd[name].register_forward_hook(init_actquant(name)))
        with torch.no_grad():
            run(modeld, next(iter(cali_loader)))
        for h in handles:
            h.remove()      
            
    before_bnt_accu = get_acc(modelp, test_loader)
    save_quant_model(modelp, 'OBC', args, key_dict)     
            
    def batchnorm_tuning(modelp):
        tqdm.write('Batchnorm tuning ...')
        modelp.load_state_dict(torch.load(model_manager.get_quantized_models()[-1], weights_only=True))
        modelp = modelp.to(DEVICE)
        loss = 0
        for batch in cali_loader:
            loss += run(modelp, batch, loss=True)

        batchnorms = find_layers(modelp, [nn.BatchNorm2d])
        for bn in batchnorms.values():
            bn.reset_running_stats()
            bn.momentum = .1
        modelp.train()
        with torch.no_grad():
            i = 0
            while i < args.bnt_batches:
                for batch in cali_loader:
                    if i == args.bnt_batches:
                        break
                    run(modelp, batch)
                    i += 1
        modelp.eval()        
        if get_acc(modelp, test_loader) > before_bnt_accu:
            tqdm.write('apply batchnorm tuning...')
            save_quant_model(modelp, 'OBC', args, key_dict)
            
    batchnorm_tuning(modelp)
    modelp.load_state_dict(torch.load(model_manager.get_quantized_models()[-1], weights_only=True))
    modelp = modelp.to(DEVICE)
    accu = get_acc(modelp, test_loader)
    tqdm.write(f'Accuracy after OBC: {accu:.4f}')
    
    dir = model_manager.get_quantized_models()[-1]
    train_loader = DatasetLoader(args.seed, args.legend, args.root).load_with_keepfile(True)
    inference_and_score(args.legend, args.root, dir, args.n_queries, train_loader, modelp)
    return accu
  






