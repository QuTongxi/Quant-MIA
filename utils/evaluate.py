import torch
import os
import json


def get_acc(model, test_loader):
    model.eval()
    acc = []
    for x, y in test_loader:
        x, y = x.cuda(), y.cuda()
        acc.append(torch.argmax(model(x), dim=1) == y)
    acc = torch.cat(acc)
    acc = torch.sum(acc) / len(acc)
    return acc.item() * 100

def save_accuracy(model_id, key_param, remarks, scores, fname="accuracy.json"):
    """
    Save the accuracy of a model to a JSON file.
    """
    filename = os.path.join(os.path.dirname(__file__), '..', fname)
    if not os.path.exists(filename):
        with open(filename, 'w') as f:
            f.write("{}")
    
    with open(filename, 'r+') as f:
        data = json.load(f)
        if key_param not in data:
            data[key_param] = {
                model_id : {'remarks': remarks, 'scores': scores}
            }
        else:
            data[key_param][model_id] = {
                'remarks': remarks,
                'scores': scores
            }
        f.seek(0)
        json.dump(data, f, indent=4)
        
def save_attack_results(key_param, model_id, attack_results, fname='accuracy.json'):
    filename = os.path.join(os.path.dirname(__file__), '..', fname)
    with open(filename, 'r+') as f:
        data = json.load(f)
        item = data[key_param][model_id]
        item['attack results'] = str(attack_results)
        f.seek(0)
        json.dump(data,f,indent=4)
    pass

