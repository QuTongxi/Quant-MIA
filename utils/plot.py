import json
import matplotlib.pyplot as plt
import numpy as np
import ast
import math
from pathlib import Path

color = {
    'AdaRound': 'tab:blue',
    'BRECQ': 'tab:orange',
    'OBC': 'tab:green',
}

legend = ''
x_param = 'wbits'

def load_json(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

def plot_accuracy(accuracy_data, full_model_accuracy, xlabel="Quantization Bits", ylabel="Test Accuracy (%)"):
    plt.figure(figsize=(4, 3))
    for name, accuracies in accuracy_data.items():
        plt.plot(accuracies.keys(), accuracies.values(), marker='o', label=name, color=color[name])

    plt.axhline(y=full_model_accuracy, color='gray', linestyle='--', label='Full Model')
    plt.xticks(next(iter(accuracy_data.values())).keys())
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.savefig("accuracy_vs_bits.pdf", format='pdf', bbox_inches='tight', dpi=300)
    plt.close()
    
    
def make_plot_pdfs(file_path="accuracy_data.json"):
    global legend, accuracy_data, attack_data
    accuracy_data = {}
    attack_data = {}
    accus = []
    attacks = {}
    data = load_json(file_path)
    for key_params, items in data.items():
        if legend not in ast.literal_eval(key_params).values():
            continue
        
        if 'target model' in key_params:
            targets = items
            for model_id, evaluations in targets.items():
                accus.append(evaluations['scores'])
                att = ast.literal_eval(evaluations['attack results'])
                for mode, res in att.items():
                    for metric, value in res.items():
                        if mode not in attacks.keys():
                            attacks[mode] = {}
                        if metric not in attacks[mode].keys():
                            attacks[mode][metric] = []
                        attacks[mode][metric].append(value)
            
        if 'quantized model' in key_params:
            quantized = items
            method = ast.literal_eval(key_params)['Type'].replace(' quantized model', '')
            wbits = ast.literal_eval(key_params)['wbits']
            if method not in accuracy_data.keys():
                accuracy_data[method] = {}
            if method not in attack_data.keys():
                attack_data[method] = {}
            
            accuracy_data[method][wbits] = []
            attack_data[method][wbits] = {}
                
            for model_id, evaluations in quantized.items():
                accuracy_data[method][wbits].append(evaluations['scores'])
                att = ast.literal_eval(evaluations['attack results'])
                for mode, res in att.items():
                    if mode not in attack_data[method][wbits].keys():
                        attack_data[method][wbits][mode] = {}
                    for metric, value in res.items():
                        if metric not in attack_data[method][wbits][mode].keys():
                            attack_data[method][wbits][mode][metric] = []
                        attack_data[method][wbits][mode][metric].append(value)
                    
    # get the means
    for method in accuracy_data.keys():
        for wbits in accuracy_data[method].keys():
            accuracy_data[method][wbits] = (float(np.mean(accuracy_data[method][wbits])),float(np.std(accuracy_data[method][wbits])))
        
    for method in attack_data.keys():
        for wbits in attack_data[method].keys():
            for mode, res in attack_data[method][wbits].items():
                for metric, values in res.items():
                    value = (float(np.mean(values)),float(np.std(values)))
                    attack_data[method][wbits][mode][metric] = value


    # get the means
    accu = (float(np.mean(accus)), float(np.std(accus)))
    for mode, res in attacks.items():
        for metric, values in res.items():
            value = (float(np.mean(values)), float(np.std(values)))
            attacks[mode][metric] = value                
            
    return accu, attacks





def plot_accuracy_with_errorbars(full_accuracy, accuracy_data, filename="accuracy_plot.pdf"):
    """
    accuracy_data: dict of {method: {wbits: (accuracy, std)}}.
    filename: output PDF path.
    Saves a 4x3 inch PDF of the plot to filename.
    """
    color_cycle = ["tab:orange", "tab:blue", "tab:green"]
    methods = list(accuracy_data.keys())  # up to three methods
    method_colors = {m: color_cycle[i] for i, m in enumerate(methods)}
    
    all_wbits = set()
    for m in methods:
        all_wbits.update(accuracy_data[m].keys())
    
    numeric_wbits = []
    for w in all_wbits:
        try:
            numeric_wbits.append(float(w))
        except (TypeError, ValueError):
            continue
    numeric_wbits = sorted(set(numeric_wbits), reverse=True)
    
    def compact_str(x):
        if math.isclose(x, int(x)):
            return str(int(round(x)))
        else:
            s = f"{x:.6f}".rstrip('0').rstrip('.')
            return s
    x_labels = [compact_str(w) for w in numeric_wbits]
    x = np.arange(len(numeric_wbits))
    
    fig, ax = plt.subplots(figsize=(4, 3), dpi=300)
    y_vals = []
    
    for m in methods:
        y = []
        yerr = []
        for w in numeric_wbits:
            val = accuracy_data[m].get(w, None)
            print(val)

            acc, std = val
            y.append(float(acc))
            yerr.append(float(std))
            y_vals.append(float(acc))
        y = np.array(y, dtype=float)
        yerr = np.array(yerr, dtype=float)
        
        ax.errorbar(
            x, y, yerr=yerr, fmt='-o', markersize=4, linewidth=1.0, capsize=3,
            elinewidth=0.8, color=method_colors[m], label=m
        )

    full_acc, full_std = full_accuracy
    ax.axhline(full_acc, color="black", linestyle="--", linewidth=1.0, label="Full Acc")
    ax.fill_between(
        ax.get_xlim(),
        full_acc - full_std,
        full_acc + full_std,
        color="gray",
        alpha=0.2
    )
    
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Quantization Bits")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    
    if y_vals:
        ymin = min(y_vals)
        ymax = max(y_vals)
        if math.isclose(ymin, ymax):
            margin = max(1.0, 0.05 * abs(ymin))
            ax.set_ylim(ymin - margin, ymax + margin)
        else:
            margin = 0.05 * (ymax - ymin)
            ax.set_ylim(ymin - margin, ymax + margin)
    fig.tight_layout()
    outp = Path(filename)
    outp.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(outp), format="pdf", bbox_inches="tight")
    plt.close(fig)
    return str(outp)

def plot_attack_with_errorbars(full_attack, attack_data, metric='TPR', mode='Online', filename="attack_plot.pdf"):
    """
    full_attack: dict, access by full_attack[mode][metric] -> (value, std)  (not used for plotting bars, but kept available)
    attack_data: dict of structure attack_data[method][wbits][mode][metric] -> (value, std)
    metric: string key for the metric to plot (y-axis)
    mode: string key to choose mode inside nested dicts
    filename: output pdf path (saved as 4x3 inch)
    """
    # color order and methods (up to 3)
    color_cycle = ["tab:orange", "tab:blue", "tab:green"]
    methods = list(attack_data.keys())[:3]
    method_colors = {m: color_cycle[i] for i, m in enumerate(methods)}
    
    # Collect all wbits across methods
    all_wbits = set()
    for m in methods:
        all_wbits.update(attack_data[m].keys())
    
    # Convert to numeric for sorting; keep only convertible keys
    numeric_wbits = []
    for w in all_wbits:
        try:
            numeric_wbits.append(float(w))
        except (TypeError, ValueError):
            continue
    numeric_wbits = sorted(set(numeric_wbits), reverse=True)  # descending order
    
    # pretty string for x labels
    def compact_str(x):
        if math.isclose(x, int(x)):
            return str(int(round(x)))
        else:
            s = f"{x:.6f}".rstrip('0').rstrip('.')
            return s
    x_labels = [compact_str(w) for w in numeric_wbits]
    n_groups = len(numeric_wbits)
    n_methods = len(methods)
    
    # positions
    ind = np.arange(n_groups)  # group x positions
    if n_methods > 0:
        total_width = 0.8
        bar_width = total_width / n_methods
    else:
        bar_width = 0.8
    
    fig, ax = plt.subplots(figsize=(4, 3), dpi=300)
    
    # For each method, collect y and yerr aligned to numeric_wbits
    for i, m in enumerate(methods):
        heights = []
        yerrs = []
        present_mask = []  # whether data exists for this (method,wbit)
        for w in numeric_wbits:
            # try numeric key then string key
            entry = attack_data[m].get(w, None)
            if entry is None:
                entry = attack_data[m].get(str(w), None)
            if entry is None:
                heights.append(np.nan)
                yerrs.append(np.nan)
                present_mask.append(False)
            else:
                # entry expected to be dict: entry[mode][metric] -> (value,std)
                try:
                    val_std = entry.get(mode, {}).get(metric, None) if isinstance(entry, dict) else None
                    if val_std is None:
                        # maybe stored at entry[mode][metric] directly if structure differs
                        val_std = entry[mode][metric]
                except Exception:
                    val_std = None
                if val_std is None:
                    heights.append(np.nan)
                    yerrs.append(np.nan)
                    present_mask.append(False)
                else:
                    val, std = val_std
                    heights.append(float(val))
                    yerrs.append(float(std))
                    present_mask.append(True)
        heights = np.array(heights, dtype=float)
        yerrs = np.array(yerrs, dtype=float)
        
        # compute bar positions for this method
        offset = (i - (n_methods - 1) / 2) * bar_width  # centers group at ind
        bar_positions = ind + offset
        
        # Only draw bars where data is present
        for pos, h, err, present in zip(bar_positions, heights, yerrs, present_mask):
            if not present or np.isnan(h):
                continue
            ax.bar(pos, h, width=bar_width*0.8, yerr=err, capsize=3,
                   align='center', color=method_colors[m], label=m if pos == bar_positions[0] else "",
                   linewidth=0.5, ecolor='black', error_kw={'elinewidth':0.8})
    
    # finalize axes
    ax.set_xticks(ind)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Quantization Bits")
    ax.set_ylabel(metric)
    ax.set_yscale('log')
    # Create legend with unique labels (avoid duplicates)
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        # keep order and uniqueness
        unique = {}
        for h, l in zip(handles, labels):
            if l not in unique:
                unique[l] = h
        ax.legend(unique.values(), unique.keys(), frameon=False)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    
    # Optional: set y-limits based on data
    # collect all plotted heights to determine limits
    all_heights = []
    for m in methods:
        for w in numeric_wbits:
            entry = attack_data[m].get(w, None) or attack_data[m].get(str(w), None)
            if entry is None:
                continue
            try:
                val_std = entry.get(mode, {}).get(metric, None) if isinstance(entry, dict) else None
                if val_std is None:
                    val_std = entry[mode][metric]
            except Exception:
                val_std = None
            if val_std is not None:
                val, std = val_std
                all_heights.append(float(val))
    
    fig.tight_layout()
    outp = Path(filename)
    outp.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(outp), format="pdf", bbox_inches="tight")
    plt.close(fig)
    return str(outp)

if __name__ == "__main__":
    legend = 'cifar10'
    full_model_accuracy, full_attack = make_plot_pdfs(r'/home/qtx/workspace/quant-mia/accuracy.json')
    plot_accuracy_with_errorbars(full_model_accuracy, accuracy_data, filename="accuracy_vs_bits.pdf")
    plot_attack_with_errorbars(full_attack, attack_data)
    
                
                    
            
                
