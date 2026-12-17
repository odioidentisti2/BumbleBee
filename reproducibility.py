import torch

from hparameters import reproducibility_params

RAND_SEED = reproducibility_params['RAND_SEED']

def _set_torch_seed():
    torch.manual_seed(RAND_SEED)
    torch.cuda.manual_seed_all(RAND_SEED)
    
def _use_deterministic_algorithms(device):
    if device.type == 'cuda':
        import os
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)

def torch_generator():  # For reproducibility in DataLoader
    g = torch.Generator()
    g.manual_seed(RAND_SEED)
    return g

def configure_reproducibility(device, deterministic=False):
    _set_torch_seed()
    if deterministic:
        # (MSELoss => regression is deterministic enough ?)
        _use_deterministic_algorithms(device)
