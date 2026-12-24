from pprint import pformat


OPTIMAL_BATCH_SIZE = {'cpu': 8, 'cuda': 64}  # For speed/memory tradeoff (DON'T USE FOR TRAINING)
EXPLAIN_BATCH_SIZE = 8
BINARY_VALUES = (-1, 1)  # (low, high) target values for binary classification


reproducibility_params = {
    'RAND_SEED': 42,
    # 'RAND_SEED': 15,
}

early_stop_params = {
    'val_steps_fraction': 0.02,  # Validate every val_steps_fraction of the max_steps budget
    'patience': 5,
    'min_delta': 0,
}

model_params = {
    'layer_types': ['M', 'M', 'M', 'P'],  # layers after P only if PMA seeds > 1
    'in_out_mlp': 128,
    'hidden_dim': 128,
    'mlp_expansion': 2,
    'ESA_dropout': 0.0,
    'BATCH_DEBUG': False,  # Debug: use batch Attention even on CPU
}

attention_params = {
    'heads': 8,
    'seeds': 1,
    'SAB_dropout': 0.0,
    'PMA_dropout': 0.0,
}

parameters = (reproducibility_params, model_params, attention_params)

def parameter_summary():
    lines = ["PARAMETERS:"]
    for dict in parameters:
        lines.append(pformat(dict))
    return '\n' + '\n'.join(lines)



    ## ESA: README
    # lr = 0.0001
    # BATCH_SIZE = 128
    # HIDDEN_DIM = 256  (= graph_dim)
    # MLP_hidden_dim = 256 (graph-level) or 512 (node-level)
    # NUM_HEADS = 16  (= 4 in the template)
    # LAYER_TYPES = 'MMSP' default; 'MSMSMP' graph-level
    # DROPOUT = 0 !!!!!!!!!
    # weight_decay = 1e-10 nel README (useless)
    ## ESA (hardcoded)
    # PMA seeds = 32
    # model's MLP hidden dimension = 128
    # model's MLP dropout = 0