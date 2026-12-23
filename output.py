import csv

from logging_config import getLogger
logger = getLogger(__name__)


def save_predictions(testset, out_name="predictions.csv"):
    """Save id, smiles, label and prediction for each graph in a testset to CSV."""
    from bumblebee import get_path  # local import: bumblebee imports this module

    if testset.logits is None:
        raise ValueError("testset.logits is None: run test() before saving predictions")
    if len(testset.logits) != len(testset.graphs):
        raise ValueError("logits and graphs length mismatch")

    path = get_path(out_name, read=False)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'smiles', 'target', 'prediction'])
        for r in testset.records:
            prediction = round(testset.logits[r.graph_idx], 2) if r.graph_idx is not None else ''
            writer.writerow([
                r.id,
                r.smiles,
                r.label,
                prediction,                       # raw model output, at most 2 decimals; '' for invalid
            ])
    logger.info(f"\nPredictions written to: {path}")
    return path




def merge_predictions(dataset_csv, predictions_csv, output_csv,
                      dataset_id_col="Id", pred_id_col="id",
                      pred_col="prediction", new_col="ToxBumblebee"):
    # id -> prediction (last occurrence wins), rounded to at most 2 decimals
    predictions = {}
    with open(predictions_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = row[pred_id_col].strip()
            value = row[pred_col].strip()
            if key and value:
                predictions[key] = round(float(value), 2)

    with open(dataset_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames + [new_col]
        rows = list(reader)

    for row in rows:
        key = (row.get(dataset_id_col) or "").strip()
        row[new_col] = predictions.get(key, "")  # '' for discarded rows

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
