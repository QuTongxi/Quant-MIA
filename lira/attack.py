import argparse
import functools
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
from sklearn.metrics import auc, roc_curve

import sys
dir = os.path.dirname(__file__)
sys.path.append(os.path.join(dir, '../../..', 'utils'))
from utils.modelutils import model_manager
from utils.evaluate import save_attack_results
from pathlib import Path

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

attack_results = {}
shadow_scores = []
shadow_keep = []


def sweep(score, x):
    """
    Compute a ROC curve and then return the FPR, TPR, AUC, and ACC.
    """
    fpr, tpr, _ = roc_curve(x, -score)
    acc = np.max(1 - (fpr + (1 - tpr)) / 2)
    return fpr, tpr, auc(fpr, tpr), acc

def load_data(args, keep_file, score_file):
    global target_keep, target_scores, attack_results
    target_scores = []
    target_keep = []
    
    target_keep.append(np.load(keep_file))
    target_scores.append(np.load(score_file))
    
    target_keep = np.array(target_keep)
    target_scores = np.array(target_scores)
    
    attack_results = {}
    
def load_shadow_data(base_dir, n_shadows):
    keep_list = []
    scores_list = []

    for i in range(n_shadows):
        shadow_dir = os.path.join(base_dir, str(i))
        if not os.path.isdir(shadow_dir):
            raise ValueError(f"Directory {shadow_dir} does not exist.")

        # 构造文件路径
        data_file = os.path.join(shadow_dir, f"{i}.npy")
        scores_file = os.path.join(shadow_dir, f"{i}_scores.npy")

        # 检查文件是否存在
        if os.path.exists(data_file):
            data = np.load(data_file)
            keep_list.append(data)
        else:
            raise ValueError(f"File {data_file} does not exist.")

        if os.path.exists(scores_file):
            scores = np.load(scores_file)
            scores_list.append(scores)
        else:
            raise ValueError(f"File {scores_file} does not exist.")

    global shadow_scores, shadow_keep
    shadow_keep = np.array(keep_list)
    shadow_scores = np.array(scores_list)


def generate_ours(
    keep,
    scores,
    check_keep,
    check_scores,
    in_size=100000,
    out_size=100000,
    fix_variance=False,
):
    """
    Fit a two predictive models using keep and scores in order to predict
    if the examples in check_scores were training data or not, using the
    ground truth answer from check_keep.
    """

    dat_in = []
    dat_out = []

    for j in range(scores.shape[1]):
        dat_in.append(scores[keep[:, j], j, :])
        dat_out.append(scores[~keep[:, j], j, :])

    in_size = min(min(map(len, dat_in)), in_size)
    out_size = min(min(map(len, dat_out)), out_size)

    dat_in = np.array([x[:in_size] for x in dat_in])
    dat_out = np.array([x[:out_size] for x in dat_out])

    mean_in = np.median(dat_in, 1)
    mean_out = np.median(dat_out, 1)

    if fix_variance:
        std_in = np.std(dat_in)
        std_out = np.std(dat_in)
    else:
        std_in = np.std(dat_in, 1)
        std_out = np.std(dat_out, 1)

    prediction = []
    answers = []
    for ans, sc in zip(check_keep, check_scores):
        pr_in = -scipy.stats.norm.logpdf(sc, mean_in, std_in + 1e-30)
        pr_out = -scipy.stats.norm.logpdf(sc, mean_out, std_out + 1e-30)
        score = pr_in - pr_out

        prediction.extend(score.mean(1))
        answers.extend(ans)

    return prediction, answers


def generate_ours_offline(
    keep,
    scores,
    check_keep,
    check_scores,
    in_size=100000,
    out_size=100000,
    fix_variance=False,
):
    """
    Fit a single predictive model using keep and scores in order to predict
    if the examples in check_scores were training data or not, using the
    ground truth answer from check_keep.
    """
    dat_in = []
    dat_out = []

    for j in range(scores.shape[1]):
        dat_in.append(scores[keep[:, j], j, :])
        dat_out.append(scores[~keep[:, j], j, :])

    out_size = min(min(map(len, dat_out)), out_size)

    dat_out = np.array([x[:out_size] for x in dat_out])

    mean_out = np.median(dat_out, 1)

    if fix_variance:
        std_out = np.std(dat_out)
    else:
        std_out = np.std(dat_out, 1)

    prediction = []
    answers = []
    for ans, sc in zip(check_keep, check_scores):
        score = scipy.stats.norm.logpdf(sc, mean_out, std_out + 1e-30)

        prediction.extend(score.mean(1))
        answers.extend(ans)
    return prediction, answers


def generate_global(keep, scores, check_keep, check_scores):
    """
    Use a simple global threshold sweep to predict if the examples in
    check_scores were training data or not, using the ground truth answer from
    check_keep.
    """
    prediction = []
    answers = []
    for ans, sc in zip(check_keep, check_scores):
        prediction.extend(-sc.mean(1))
        answers.extend(ans)

    return prediction, answers

def attack_one(fn, legend, sweep_fn=sweep):
    """
    Generate the ROC curves by using ntest models as test models and the rest to train.
    """

    prediction, answers = fn(shadow_keep, shadow_scores, target_keep, target_scores)
    fpr, tpr, auc, acc = sweep_fn(np.array(prediction), np.array(answers, dtype=bool))
    low = tpr[np.where(fpr < 0.001)[0][-1]]

    attack_results[legend] = {
        'AUC': float(auc),
        'ACC': float(acc),
        'TPR': float(low),
    }

def attack_model():
    attack_one(functools.partial(generate_ours), 'Online')
    attack_one(functools.partial(generate_ours, fix_variance=True), 'Online Fixed')
    attack_one(functools.partial(generate_ours_offline), 'Offline')
    attack_one(functools.partial(generate_ours_offline, fix_variance=True), 'Offline Fixed')
    attack_one(generate_global, 'Global')    

def attack(args):
    args = argparse.Namespace(**args) 
    global attack_results
    attack_results = {}
    
    # load shadow models
    dir = os.path.join(os.path.dirname(__file__), f'../experiments/shadows-{args.legend}')
    load_shadow_data(base_dir=dir, n_shadows=args.n_shadows)
    
    # attack full model
    if model_manager.get_target():
        load_data(args, model_manager.get_keep_file(), model_manager.get_keep_file().replace('.npy', '_scores.npy'))
    attack_model()
    save_attack_results(model_manager.get_target_params(), model_manager.get_target()[1], attack_results)
    
    # attack quantized models
    for model in model_manager.get_quantized_models():
        load_data(args, model_manager.get_keep_file(), model.replace('.pt', '_scores.npy'))
        attack_model()
        model_id = Path(model).stem
        save_attack_results(model_manager.get_quant_params()[model], model_id, attack_results)


    
    