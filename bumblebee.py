import torch
import base64
import io

from input_data import read_csv
from molecular_data import Testset, Trainingset
from trainer import Trainer
from model import MAG
from explainer_att import AttentionExplainer
from explainer_ig import IGExplainer
from reproducibility import configure_reproducibility

# Utilities
from pathlib import Path
from typing import Literal
from pprint import pformat

# # CV
# from preprocessing import cv_subsets
# import statistics

# CLI
import datasets
from parameters import parameter_summary

# Log
from logging_config import getLogger
logger = getLogger(__name__)


# Global
DEVICE = None  # To be initalized by main or GUI
EXPLAINERS = (AttentionExplainer, IGExplainer)


def init_device() -> str:
    global DEVICE
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return str(DEVICE)

def get_path(file_name, read=True):
    file_name = Path(file_name)
    ext = file_name.suffix
    if ext == '.csv':
        base_dir = Path('DATASETS')
    elif ext == '.pt':
        base_dir = Path('MODELS')
    else:
        raise ValueError(f'Unsupported file type "{file_name.name}": \
                         expected .csv or .pt')
    path = base_dir / file_name
    if read and not path.is_file():
        raise ValueError(f'File not found: "{file_name}"')
    return path



class _Model(MAG):
    def __init__(self, device, binary_map=None):
        super().__init__(device)
        self.binary_map = binary_map
        self.is_binary = self.binary_map is not None  # for compatibility test only
        self.calibration_data = None
        self.flip_colors = None
        self.explainers = []

    def set_explainers(self, cls_list, flip_colors):
        self.flip_colors = flip_colors
        self.explainers = [cls(self.calibration_data, flip_colors) for cls in cls_list]


def save(model: _Model, model_name: str,) -> None:
    ckpt = {
        'state_dict': model.state_dict(),
        'binary_map': model.binary_map,
        'flip_colors': model.flip_colors,
        'calibration': model.calibration_data,
    }
    path = get_path(model_name, read=False)
    torch.save(ckpt, path)
    logger.info(f"\nModel saved to: {path}")


def load(model_name: str) -> _Model:
    path = get_path(model_name)
    ckpt = torch.load(path, map_location=DEVICE)
    legacy = 'binary_map' not in ckpt  # old ckpts store task/tox_map
    binary_map = ckpt['binary_map'] if not legacy else ckpt.get('tox_map')
    model = _Model(DEVICE, binary_map)
    model.load_state_dict(ckpt['state_dict'])
    model.calibration_data = ckpt['calibration']
    flip_colors = ckpt['flip_colors'] if not legacy else False
    model.set_explainers(EXPLAINERS, flip_colors)
    task = 'binary classification' if model.is_binary else 'regression'
    logger.info(f"\nLoaded {task} model: {model_name}")
    return model


# def crossvalidation(dataset_info, folds=5):
#     logger.info(f"\nCross-Validation on: {dataset_info['path']}")
#     graphs = load_from_csv(dataset_info)
#     cv_tracker = statistics.CVTracker()
    
#     for fold, (train_indices, test_indices) in enumerate(cv_subsets(len(graphs), folds), start=1):
#         logger.debug(parameter_summary())
#         reproducibility.set_torch_seed()
#         logger.info(f"Fold {fold}/{folds}", highlight=True)

#         trainingset  = Trainingset([graphs[i] for i in train_indices])
#         testset      = Testset([graphs[i] for i in test_indices])
#         logger.info(f"Train size: {len(trainingset)}, Test size: {len(testset)}")

#         trainer = Trainer(dataset_info['task'], DEVICE)
#         trainer.tracker.accumulate = True  # keep all runs
#         trainer.train(MAG(DEVICE), trainingset, val_set=testset)
#         cv_tracker.add_fold(trainer.tracker.metrics())    
    
#     logger.info(cv_tracker.summary())  # Print summary


def load_dataset(file_name: str, 
                 csv_headers: dict,
                 kind: Literal["Training", "Test", "Validation"]):
    logger.info(f"\n{kind} set: {file_name}")

    # CSV
    path = get_path(file_name)
    smiles, labels, ids, skipped = read_csv(path, csv_headers)
    if smiles:
        skipped_msg = ""
        if skipped:
            skipped_msg = f", of which {len(skipped)} were discarded (blank cells)"
        logger.info(f" Parsed {len(smiles) + len(skipped)} rows" + skipped_msg)    
    else:
        raise ValueError("All rows were discarded: check the input file for blank cells.")

    logger.info("\nLoading...")
    if kind == "Training":
        dataset = Trainingset(smiles, labels, ids)
    else:
        dataset = Testset(smiles, labels, ids)
        
    logger.info(f" Loaded {len(dataset)} structures")
    return dataset


def compatibility_check(train_or_model: Trainingset | _Model, test: Testset):
    # model drops is_numeric and label_set attributes!
    if test.is_blind: return True
    if not train_or_model.is_binary: return test.is_numeric
    if train_or_model.is_binary:
        if isinstance(train_or_model, Trainingset):
            known_labels = train_or_model.label_set
        else:
            known_labels = set(train_or_model.binary_map)
        return test.label_set <= known_labels
    return False

    
def train(trainingset: Trainingset, val_set: Testset | None = None, 
          binary_map: dict = None, flip_colors: bool = False) -> _Model: 
       
    ### Reproducibility
    # Should I end the deterministic behaviour after training?
    configure_reproducibility(DEVICE, deterministic=trainingset.is_binary)
    logger.debug(f"\n(DETERMINISTIC algorithms = {trainingset.is_binary})")

    model = _Model(DEVICE, binary_map)
    trainer = Trainer(binary_map)

    ### Sanity check
    if val_set and not compatibility_check(trainingset, val_set):
        raise ValueError("Training and validation sets are incompatible")
    if model.binary_map:
        assert trainingset.label_set == set(model.binary_map), \
            "binary map and training labels disagree"

    ### DEBUG
    logger.debug(parameter_summary())

    ### Train
    logger.info("\nTraining...")
    trainer.train(model, trainingset, val_set=val_set)

    ### Explainers (calibration) 
    logger.info("\nCalibrating...")
    model.calibration_data = trainer.calibrate(model, trainingset)
    model.set_explainers(EXPLAINERS, flip_colors)

    logger.info("\nTraining completed.")

    # DEBUG
    save(model, "model.pt")

    return model


def test(testset: Testset, model: _Model) -> None:   
    ### Sanity check
    if not compatibility_check(model, testset):
        raise ValueError("Model and testset are incompatible")

    logger.info("\nTesting...")
    trainer = Trainer(model.binary_map)
    trainer.eval(model, testset, flag="Test")


def GUI_explain(model: _Model, testset: Testset):
    streams = (e.explain(model, testset) for e in model.explainers)
    for explanations in zip(*streams):
        payload = {}
        for e, (graph, attributions) in zip(model.explainers, explanations):
            e.summary(graph, attributions, testset.logits[graph.idx])  # DEBUG
            payload[e.name] = {
                "image": "data:image/png;base64," + base64.b64encode(
                    e.depict(graph, attributions)).decode(),
                "prediction": testset.logits[graph.idx],
                **e.extras(),
                "edges": [{"name": f"edge{bond_index}", "weight": float(weight)}
                            for bond_index, weight in enumerate(attributions.tolist())],
            }
        yield payload


def _main_loop(dataset_info, model_name=None):

    csv_headers = dataset_info['csv_headers']
    train_name, test_name = dataset_info['train'], dataset_info['test']
    binary_map = dataset_info['binary_map']
    flip_colors = dataset_info['flip_colors']
    
    if not model_name:  # Train model

        ### Training set
        trainingset = load_dataset(train_name, csv_headers, kind="Training")

        ### Load validation set (optional)
        # validation_set = None
        # validation_set = load_dataset(test_info, csv_headers, kind="Validation")

        ### Train model
        model = train(trainingset, val_set=None, binary_map=binary_map, flip_colors=flip_colors)

        ## Statistics on Training set
        # logger.info("\nEvaluating on training set...")
        # trainer.eval(model, trainingset, flag="Train")

        ### Save model
        # model_name = "T4_MUTA_100e.pt"
        # save(model, model_name)
        # model = load(model_name)

    else:  # Load saved model
        model = load(model_name)

    ### Test
    testset = load_dataset(test_name, csv_headers, kind="Test")
    test(testset, model)

    ### Explain
    EXPLAIN = True
    if not EXPLAIN:
        return
    if hasattr(model, "calibration_data") and model.calibration_data is not None:
        logger.debug("CALIBRATION DATA", highlight=True)
        logger.debug(pformat(model.calibration_data))
        
        from PIL import Image

        # DEBUG: check if running in Google Colab
        IN_COLAB = False
        try:
            import google.colab
            IN_COLAB = True
            from IPython.display import display
        except ImportError:
            pass

        streams = (e.explain(model, testset) for e in model.explainers)
        intensity = 1.0
        for explanations in zip(*streams):
            while True:
                for e, (graph, attributions) in zip(model.explainers, explanations):
                    e.summary(graph, attributions, testset.logits[graph.idx])
                    png = e.depict(graph, attributions, intensity)
                    image = Image.open(io.BytesIO(png)).convert("RGBA")
                    white_background_image = Image.alpha_composite(
                        Image.new("RGBA", image.size, "white"), image).convert("RGB")
                    if IN_COLAB:
                        display(white_background_image)
                    else:
                        white_background_image.show()
                user_input = input("Enter = next, '+'/'-' = intensity: ")
                plus_count = user_input.count('+')
                minus_count = user_input.count('-')
                if plus_count + minus_count == 0:
                    break
                intensity *= (2 ** plus_count) / (2 ** minus_count)


if __name__ == "__main__":
    import time
    logger.info(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')}")

    device = init_device()
    logger.info(f"DEVICE: {device}")

    # dataset_info = datasets.logp
    dataset_info = datasets.muta

    model_name = None
    # model_name = 'T4_LOGp_100e.pt'
    # model_name = 'T4_MUTA_HINGE(-1,1)_100e.pt'

    # logger.debug("CV, MUTA, early stop")

    start_time = time.time()
    # crossvalidation(trainingset_info, DEVICE)
    _main_loop(dataset_info, model_name)
    logger.info(f"\nTOTAL TIME: {time.time() - start_time:.0f}s")










#  TO BE PLACED INSIDE MAIN TO DEBUG SEED DIVERSITY
    # with torch.no_grad():
    #     pma = model.esa.decoder[-1].attention  # shortcut

    #     seeds = pma.S.squeeze(0)
    #     print("Seed pairwise dist mean:", torch.cdist(seeds, seeds).mean().item())

    #     q = pma.mha.fc_q(seeds)
    #     q_ln = pma.mha.ln_q(q)
    #     print("Query pairwise dist mean:", torch.cdist(q_ln, q_ln).mean().item())

    #     sample = next(iter(DataLoader(testset, batch_size=PARAMS['batch_size'])))
    #     sample = sample.to(DEVICE)
    #     q_batch = pma.mha.ln_q(pma.mha.fc_q(pma.S.repeat(sample.num_graphs, 1, 1)))
    #     enc_out = model.get_encoder_output(sample, BATCH_DEBUG)
    #     k_batch = pma.mha.ln_k(pma.mha.fc_k(enc_out))
    #     logits = torch.einsum('bshd,bthd->bhst',
    #                           q_batch.view(sample.num_graphs, -1, pma.mha.num_heads, 128 // pma.mha.num_heads),
    #                           k_batch.view(sample.num_graphs, -1, pma.mha.num_heads, 128 // pma.mha.num_heads))
    #     print("Attention logit std per head:", logits.std(dim=-1).mean().item())

    #     print("Key pairwise distances (first graph, first 10 edges):")
    #     k_sample = k_batch[0, :10]  # [10, num_heads * head_dim]
    #     print(torch.cdist(k_sample, k_sample).mean().item())
        
    #     print("\nEncoder output variance per edge (first graph):")
    #     print(enc_out[0].var(dim=0).mean().item())  # variance across feature dims

    #     return
