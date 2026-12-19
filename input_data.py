import csv
import math


def is_blank(cell):
    return cell is None or not cell.isprintable() or not cell.strip()


def distinct_labels(values):
    """Distinct non-blank values (as a set)."""
    return {v for v in values if not is_blank(v)}


def is_numeric(labels):
    """Every label parses as a finite number (blanks already excluded)."""
    if not labels:
        return False
    try:
        return all(math.isfinite(float(v)) for v in labels)
    except (TypeError, ValueError):
        return False


def preview_csv(path, limit=100):
    """One dict per column: header, values, is_numeric, is_binary, and
    distinct_labels (the ≤2 distinct labels, or None when there are more).
    Returns (columns, total_rows): total_rows is the number of data rows in the file.
    """
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        headers = next(reader, [])
        rows = list(reader)
    columns = []
    for idx, header in enumerate(headers):
        label_set = distinct_labels(row[idx] if idx < len(row) else '' for row in rows)
        columns.append({
            'header': header,
            'values': [row[idx] if idx < len(row) else '' for row in rows[:limit]],
            'is_numeric': is_numeric(label_set),
            'is_binary': len(label_set) == 2,
            'distinct_labels': sorted(label_set) if len(label_set) <= 2 else None
        })
    return columns, len(rows)


def read_csv(path, headers: dict, split=None):
    """Load rows from a CSV file.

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
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if split and split_key and row[split_key] != split:
                continue  # skip if wrong split
            # Sanity check
            if is_blank(row[smiles_key]) or \
                target_key and is_blank(row[target_key]):
                skipped.append(i)
                continue
            smiles.append(row[smiles_key])
            if target_key: labels.append(row[target_key])
            if id_key: ids.append(row[id_key])
    return smiles, labels, ids, skipped