"""
Dataset loader for Goldin et al. 2022 (Mouse Natural Images & Repeated Test Presentations).
Contains 41 quality-filtered RGCs, 3160 training natural scenes, and 30-trial repeated test scenes.
"""
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

class Goldin2022RetinaDataset(Dataset):
    def __init__(self, h5_path, split='train', response_type='firing_rate_300ms'):
        """
        h5_path: path to mouse-session-1_structured_data.h5
        split: 'train' or 'test'
        response_type: 'firing_rate_300ms' or 'binned'
        """
        self.h5_path = h5_path
        self.split = split
        self.response_type = response_type
        
        with h5py.File(h5_path, 'r') as f:
            # Stimulus shape: (N, 108, 108)
            self.stimulus = np.array(f[split]['stimulus'], dtype=np.float32)
            # Response shape: (41, N) -> transpose to (N, 41)
            resp = np.array(f[split]['response'][response_type], dtype=np.float32)
            self.response = resp.T # (N, 41)
            self.num_cells = self.response.shape[1]
            self.num_samples = self.stimulus.shape[0]
            
            # If test split, load repeated trials for noise ceiling
            self.repeats = {}
            if split == 'test' and 'repeats' in f['test']:
                for cell_k in f['test']['repeats'].keys():
                    # Each cell repeated array is (30 trials, 30 stimuli)
                    self.repeats[cell_k] = np.array(f['test']['repeats'][cell_k], dtype=np.float32)
                    
    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Shape: (1, 108, 108)
        img = torch.from_numpy(self.stimulus[idx]).unsqueeze(0)
        # Shape: (num_cells,)
        rates = torch.from_numpy(self.response[idx])
        return img, rates

    def get_test_repeats(self):
        """
        Returns dictionary of repeated trials for noise-ceiling calculation.
        """
        return self.repeats
