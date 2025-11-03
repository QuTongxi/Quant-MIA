import numpy as np
from tqdm import tqdm
import os
dir = os.path.dirname(__file__)
path = os.path.join(dir, '../../..', 'utils')
import sys
sys.path.append(path)
from utils.loader import DatasetLoader, SeedManager
from utils.modelutils import model_manager


def load_one(save_dir, dataset, datapath):
    """
    This loads a logits and converts it to a scored prediction.
    """
    opredictions = np.load(save_dir.replace('.pt', '_logits.npy'))  # [n_examples, n_augs, n_classes]

    # Be exceptionally careful.
    # Numerically stable everything, as described in the paper.
    predictions = opredictions - np.max(opredictions, axis=-1, keepdims=True)
    predictions = np.array(np.exp(predictions), dtype=np.float64)
    predictions = predictions / np.sum(predictions, axis=-1, keepdims=True)

    labels = get_labels(dataset, datapath)  # TODO generalize this

    COUNT = predictions.shape[0]
    y_true = predictions[np.arange(COUNT), :, labels[:COUNT]]

    tqdm.write("mean acc"+str(np.mean(predictions[:, 0, :].argmax(1) == labels[:COUNT])))

    predictions[np.arange(COUNT), :, labels[:COUNT]] = 0
    y_wrong = np.sum(predictions, axis=-1)

    logit = np.log(y_true + 1e-45) - np.log(y_wrong + 1e-45)
    np.save(save_dir.replace('.pt', '_scores.npy'), logit)

def get_labels(legend, dpath):
    dataset = DatasetLoader(SeedManager(), legend, dpath)._get_dataset(True)
    all_labels = []
    for i in range(len(dataset)):
        _, label = dataset[i]
        all_labels.append(label)
    return np.array(all_labels)
      
         
def run_inference(queries, train_dl, model, save_dir):
    model.eval()
    logits_n = []
    dev = next(model.parameters()).device
    for i in range(queries):
        logits = []
        for x, _ in train_dl:
            x = x.to(dev)
            outputs = model(x)
            logits.append(outputs.cpu().detach().numpy())
        logits_n.append(np.concatenate(logits))
    logits_n = np.stack(logits_n, axis=1)
    path = save_dir.replace('.pt', '_logits.npy')
    np.save(path, logits_n)
    
def inference_and_score(dataset, datapath, save_dir, queries, train_dl, model):
    run_inference(queries, train_dl, model, save_dir)
    load_one(save_dir, dataset, datapath)