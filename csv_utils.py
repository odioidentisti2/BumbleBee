import csv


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
        A (smiles, labels, ids, skipped) tuple:
        - smiles: SMILES strings of the kept rows.
        - labels: target values of the kept rows ([] if no 'target' column).
        - ids: identifier values of the kept rows ([] if no 'id' column).
        - skipped: indices of the rows dropped because a SMILES cell (always)
          or a mapped target cell was blank.

    """
    smiles_key = headers['smiles']
    target_key = headers.get('target')
    id_key = headers.get('id')
    split_key  = headers.get('split')
    smiles, labels, ids, skipped = [], [], [], []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if split and split_key and row[split_key] != split:
                continue  # skip if wrong split
            # Sanity check
            if _is_blank(row[smiles_key]) or \
                target_key and _is_blank(row[target_key]):
                skipped.append(i)
                continue
            smiles.append(row[smiles_key])
            if target_key: labels.append(row[target_key])
            if id_key: ids.append(row[id_key])
    return smiles, labels, ids, skipped