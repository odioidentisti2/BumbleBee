import csv

from molecular_data import MoleculeRecord


def read_csv(path, headers: dict, split=None):
    """Load graphs from a CSV file.

    Args:
        path: Path to the CSV file.
        headers: Mapping of field name -> CSV column header.
            Keys and their meaning:
                'smiles' (required): column containing SMILES strings.
                'target' (optional): column containing labels / values.
                'id'     (optional): identifier column.
                'split'  (optional): column holding the split label.
        split: If given, keep only rows where the split column equals this value.
    """
    smiles_key = headers['smiles']
    target_key = headers.get('target')
    id_key = headers.get('id')
    split_key  = headers.get('split')
    records = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if split and split_key and row[split_key] != split:
                continue  # skip if wrong split
            record = MoleculeRecord(
                id=row[id_key] if id_key else None,
                smiles=row[smiles_key],
                label=row[target_key] if target_key else None
            )            
            records.append(record)
    return records