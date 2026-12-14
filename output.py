def export_predictions(dataset_info, model, out_name="predictions.csv"):
    import csv
    """Test `model` on dataset_info['test'] and dump id, smiles, target, prediction."""
    if isinstance(model, str):
        model = load(model)

    testset = load_dataset(dataset_info['test'], dataset_info['csv_headers'], kind="Test")
    test(testset, model)  # fills testset.logits

    path = get_path(out_name, read=False)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'smiles', 'target', 'prediction'])
        for graph in testset.graphs:
            writer.writerow([
                getattr(graph, 'id', ''),
                graph.smiles,
                getattr(graph, 'label', ''),          # raw target; '' for blind test sets
                testset.logits[graph.idx],            # raw model output
            ])
    logger.info(f"\nPredictions written to: {path}")
    return testset
