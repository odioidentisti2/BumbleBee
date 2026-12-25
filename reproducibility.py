import torch

from _hparameters import reproducibility_params

RAND_SEED = reproducibility_params['RAND_SEED']

def _set_torch_seed():
    torch.manual_seed(RAND_SEED)
    torch.cuda.manual_seed_all(RAND_SEED)

def torch_generator():  # For reproducibility in DataLoader
    g = torch.Generator()
    g.manual_seed(RAND_SEED)
    return g

def configure(deterministic=False):
    _set_torch_seed()
    # (MSELoss => regression is deterministic enough ?)
    torch.use_deterministic_algorithms(deterministic)
