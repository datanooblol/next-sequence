from itertools import chain, combinations
import torch

def create_powerset(set_seeds:list):
    set_seeds = list(set_seeds)
    return list(
        chain.from_iterable(
            combinations(set_seeds, i) for i in range(0, len(set_seeds)+1)
        )
    )

def create_shap_pad_mask(n_features, powerset:list):
    pad_mask = torch.tensor([[0]*n_features for _ in range(2**n_features)])
    for idx, s in enumerate(powerset):
        pad_mask[idx, s] = 1
    return pad_mask
