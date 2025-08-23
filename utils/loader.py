import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
import dataset as dset
import pytorch_lightning as pl
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, Subset
import random as rd
from tqdm import tqdm

dataset_check = True

class SeedManager:
    def __init__(self):
        self.seed = None
    
    def set_seed(self, seed=42):
        tqdm.write(f"Setting seed to {seed}")
        self.seed = seed
        self.seed_all()
        
    def seed_all(self):
        assert self.seed is not None, "Seed must be set before calling seed_all."
        pl.seed_everything(self.seed)
        np.random.seed(self.seed)
        
    def get_seed(self):
        assert self.seed is not None, "Seed must be set before calling get_seed."
        return self.seed
    
    def random_seed(self):
        self.seed = rd.randint(0, 100000)
        
    def __str__(self):
        return str(self.seed)
    
    def __repr__(self):
        return str(self.seed)

    
class DatasetLoader:
    def __init__(self, seed_manager=None, legend="", root=""):
        self.seed_manager = seed_manager
        self.config(legend, root)
        pass
    
    def config(self, legend, root):
        self.legend = legend
        self.root = root
    
    def random_subset(self, dataset, num_samples):
        """
        Returns a random subset of the dataset.
        """
        if self.seed_manager is not None:
            np.random.seed(self.seed_manager.get_seed())
        else:
            RuntimeWarning("no seed manager found. Using random seed.")
        idx = np.arange(len(dataset))
        np.random.shuffle(idx)
        return Subset(dataset, idx[:num_samples])
    
    def _get_dataset(self, train):
        try:
            cls = getattr(dset, self.legend)
        except:
            raise ValueError(f"Class {self.legend} not found in dset")        
        if callable(cls):
            global dataset_check
            my_dataset = cls(self.root, train=train, transform = cls.train_trans if train else cls.test_trans, download = dataset_check)
            dataset_check = False
        else: 
            raise TypeError(f"Name {cls} is not callable")
        return my_dataset
        
    def load_with_keepfile(self, train:bool, num_samples=-1, batch_size=32, keep_file=None, shuffle=False):
        my_dataset = self._get_dataset(train)
        if not train: assert num_samples == -1, "num_samples should be -1 for test dataset"
        
        if keep_file is not None:
            tqdm.write(f"loading dataset with {Path(keep_file).name}")
            keep_bool = np.load(keep_file)
            keep = np.where(keep_bool)[0]
            my_dataset = Subset(my_dataset, keep)
            
        if num_samples != -1:
            my_dataset = self.random_subset(my_dataset, num_samples)
            
        my_loader = DataLoader(my_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4, pin_memory=True)
        # my_loader = DataLoader(my_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        return my_loader
    