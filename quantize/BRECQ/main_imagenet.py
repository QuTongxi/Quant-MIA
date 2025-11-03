import argparse
import torch
import torch.nn as nn
from .quant import *
from .models.resnet import resnet18

import os
import sys
dir = os.path.dirname(__file__)
sys.path.append(os.path.join(dir, '../../..', 'utils'))
sys.path.append(os.path.join(dir, '../../..', 'lira'))
from utils.loader import DatasetLoader
from utils.modelutils import save_quant_model, model_manager
from utils.evaluate import get_acc
from lira.prepare import inference_and_score
from tqdm import tqdm

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        tqdm.write('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'
    
    
def get_train_samples(cali_loader):
    train_data = []
    for batch in cali_loader:
        train_data.append(batch[0])
    return torch.cat(train_data, dim=0)

def main_BRECQ(args, key_dict=None):
    args = argparse.Namespace(**args)
    dtloader = DatasetLoader(args.seed, args.legend, args.root)
    cali_loader = dtloader.load_with_keepfile(True, args.n_samples, args.batch_size, args.keep_file)
    test_loader = dtloader.load_with_keepfile(False, batch_size=args.batch_size)
    
    nclass_dict = {
        'cifar100' : 100,
        'cifar10' : 10,
        'TinyImageNet' : 200
    }
    model = resnet18(num_classes=nclass_dict[args.legend])
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.load_state_dict(torch.load(model_manager.get_target()[0], map_location=DEVICE))
    model.eval()
    model = model.to(DEVICE)
    
    # tqdm.write(f'Accuracy of the original model: {get_acc(model, test_loader):.4f}')
    
    wq_params = {'n_bits': args.wbits, 'channel_wise': args.channel_wise, 'scale_method': 'mse', "symmetric": not args.wasym}
    aq_params = {'n_bits': args.abits, 'channel_wise': False, 'scale_method': 'mse', 'leaf_param': args.aquant}
    qnn = QuantModel(model=model, weight_quant_params=wq_params, act_quant_params=aq_params, ignore_last=False)
    qnn.to(DEVICE)
    qnn.eval()
    
    if args.set_last_layer is not None:
        module_list = []
        for m in qnn.modules():
            if isinstance(m, QuantModule):
                module_list += [m]    
        module_list[-1].weight_quantizer.bitwidth_refactor(args.set_last_layer) 
        
    cali_data = get_train_samples(cali_loader)
    
    if args.wquant:
        qnn.set_quant_state(True, False)  
    else:
        qnn.set_quant_state(False, False)  
    
    _ = qnn(cali_data[:64].to(DEVICE))

    # Kwargs for weight rounding calibration
    kwargs = dict(cali_data=cali_data, iters=args.iters_w, weight=args.weight, asym=True,
                  b_range=(args.b_start, args.b_end), warmup=args.warmup, act_quant=False, opt_mode='mse')

    def recon_model(model: nn.Module):
        """
        Block reconstruction. For the first and last layers, we can only apply layer reconstruction.
        """
        for name, module in model.named_children():
            if isinstance(module, QuantModule):
                if module.ignore_reconstruction is True:
                    tqdm.write('Ignore reconstruction of layer {}'.format(name))
                    continue
                else:
                    tqdm.write('Reconstruction for layer {}'.format(name))
                    layer_reconstruction(qnn, module, **kwargs)
            elif isinstance(module, BaseQuantBlock):
                if module.ignore_reconstruction is True:
                    tqdm.write('Ignore reconstruction of block {}'.format(name))
                    continue
                else:
                    tqdm.write('Reconstruction for block {}'.format(name))
                    block_reconstruction(qnn, module, **kwargs)
            else:
                recon_model(module)

    # Start calibration
    if args.wquant:
        recon_model(qnn)
        qnn.set_quant_state(weight_quant=True, act_quant=False)
        accu = get_acc(qnn, test_loader)
        tqdm.write(f'Weight quantization accuracy: {accu:.4f}')

    if args.aquant:
        # Initialize activation quantization parameters
        if args.wquant: qnn.set_quant_state(True, True)
        else: qnn.set_quant_state(False, True)
        with torch.no_grad():
            _ = qnn(cali_data[:64].to(DEVICE))
        # Disable output quantization because network output
        # does not get involved in further computation
        qnn.disable_network_output_quantization()
        # Kwargs for activation rounding calibration
        kwargs = dict(cali_data=cali_data, iters=args.iters_a, act_quant=True, opt_mode='mse', lr=args.lr, p=args.p)
        recon_model(qnn)
        if args.wquant: qnn.set_quant_state(True, True)
        else: qnn.set_quant_state(False, True)
        tqdm.write('Full quantization (W{}A{}) accuracy: {}'.format(args.wbits, args.abits,
                                                               get_acc(qnn, test_loader)))
        
    save_quant_model(qnn, 'BRECQ', args, key_dict=key_dict)
    accu = get_acc(qnn, test_loader)
    
    dir = model_manager.get_quantized_models()[-1]
    train_loader = dtloader.load_with_keepfile(True, batch_size=args.batch_size)
    inference_and_score(args.legend, args.root, dir, args.n_queries, train_loader, qnn)
    return accu