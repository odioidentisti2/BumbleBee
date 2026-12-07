import csv

from molecular_data import MoleculeRecord


def _is_blank(cell):
    return cell is None or not cell.isprintable() or not cell.strip()

def read_csv(path, headers: dict, split=None):
    """Load graphs from a CSV file.

    Args:
        path: Path to the CSV file.
        headers: Mapping of field name -> CSV column header.
            Keys and their meaning:
                'smiles' (required): SMILES column.
                'target' (optional): labels / values column.
                'id'     (optional): identifier column.
                'split'  (optional): split label column.
        split: If given, keep only rows where the split column equals this value.
    Returns:
        A (records, skipped) tuple: the parsed MoleculeRecords, and how many
        rows were skipped because of a blank SMILES (always) or target cell (if mapped).

    """
    smiles_key = headers['smiles']
    target_key = headers.get('target')
    id_key = headers.get('id')
    split_key  = headers.get('split')
    records = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        skipped = 0
        for row in reader:
            if split and split_key and row[split_key] != split:
                continue  # skip if wrong split
            # Sanity check
            if _is_blank(row[smiles_key]) or \
                target_key and _is_blank(row[target_key]):
                skipped += 1
                continue
            record = MoleculeRecord(
                id=row[id_key] if id_key else None,
                smiles=row[smiles_key],
                label=row[target_key] if target_key else None
            )            
            records.append(record)
    return records, skipped