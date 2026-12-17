from hparameters import BINARY_VALUES

# Mutagenicity
muta = {
    'train' : 'MUTA_train.csv',
    'test' : 'MUTA_test.csv',
    'binary_map' : {'Mutagenic': BINARY_VALUES[1], 'NON-Mutagenic': BINARY_VALUES[0]},
    'flip_colors' : False,
    'csv_headers' : {
        'smiles': 'SMILES',
        'target': 'Experimental_value',
        'id': 'Id',
        # 'split': 'Status',
    }
}


# LogP
logp = {
    'train' : 'LOGP_train.csv',
    'test' : 'LOGP_test.csv',
    'binary_map' : None,
    'flip_colors' : False,
    'csv_headers' : {
        'smiles': 'SMILES',
        'target': 'Experimental value',
        # 'split': 'Status',
    }
}



# muta_train = {
#     'task': 'binary_classification',
#     'file_name': 'MUTA_train.csv',
#     'path': 'DATASETS/MUTA_train.csv',
#     'tox_map': {'Mutagenic': 1, 'NON-Mutagenic': -1}
# }

# muta_test = {
#     'task': 'binary_classification',
#     'file_name': 'MUTA_test.csv',
#     'path': 'DATASETS/MUTA_test.csv',
# }


# logp_train = {
#     'task': 'regression',
#     'file_name': 'LOGP_train.csv',
#     'path': 'DATASETS/LOGP_train.csv'
# }

# logp_test = {
#     'task': 'regression',
#     'file_name': 'LOGP_test.csv',
#     'path': 'DATASETS/LOGP_test.csv'
# }


# SPLIT

# muta = {
#     'task': 'binary_classification',
#     'file_name': 'MUTA_SARPY_4204.csv',
#     'path': 'DATASETS/MUTA_SARPY_4204.csv',
#     'tox_map': {'Mutagenic': 1, 'NON-Mutagenic': -1},
#     # Split info (optional)
#     'train_split': 'Training',
#     'test_split': 'Test',
#     # 'split_map': {'train': 'Training', 'test': 'Test'}
# }

# logp_split = {
#     'task': 'regression',
#     'file_name': 'logp_split.csv',
#     'path': 'DATASETS/logp_split.csv',
#     # Split info (optional)
#     'train_split': 'Training',
#     'test_split': 'Test',
#     # 'split_map': {'train': 'Training', 'test': 'Test'}
# }
