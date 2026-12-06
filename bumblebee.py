import base64
import torch
import io

from csv_utils import read_csv
from molecular_data import Testset, Trainingset
from trainer import Trainer
from model import MAG
from explainer_att import AttentionExplainer
from explainer_ig import IGExplainer

from enum import StrEnum

# CV
from preprocessing import cv_subsets
import statistics

from pprint import pformat
import datasets
from parameters import parameter_summary, MODEL_BASE_DIR
import reproducibility

from logging_config import getLogger
logger = getLogger(__name__)


# Global
DEVICE = None  # To be initalized by main or GUI
EXPLAINERS = (AttentionExplainer, IGExplainer)

def init_device() -> str:
    global DEVICE
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return str(DEVICE)

def configure_reproducibility(use_deterministic: bool = True):
    reproducibility.set_torch_seed()
    if use_deterministic:
        # (MSELoss => regression is deterministic enough ?)
        reproducibility.use_deterministic_algorithms(DEVICE)
        logger.debug("\n(DETERMINISTIC algorithms)")


def save(model: MAG, model_name: str,) -> None:
    ckpt = {
        'task': model.task,
        'tox_map': model.tox_map,
        'state_dict': model.state_dict(),
        'calibration': getattr(model, 'calibration_data', None),
    }
    path = f"{MODEL_BASE_DIR}/{model_name}"
    torch.save(ckpt, path)
    logger.info(f"\nModel saved to: {path}")


def load(model_name: str) -> MAG:
    path = f"{MODEL_BASE_DIR}/{model_name}"
    ckpt = torch.load(path, map_location=DEVICE)
    model = MAG(DEVICE)
    model.load_state_dict(ckpt['state_dict'])
    model.task = ckpt['task']
    model.tox_map = ckpt.get('tox_map')
    model.calibration_data = ckpt['calibration']
    logger.info(f"\nLoaded model {model_name} with task: {model.task}")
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


class DatasetKind(StrEnum):
    TRAINING = "Training"
    TEST = "Test"
    VALIDATION = "Validation"


def load_dataset(dataset_info: dict, csv_headers: dict, kind: DatasetKind):
    logger.info(f"{kind} set: {dataset_info['file_name']}")
    logger.info("\nLoading...")
    records = read_csv(dataset_info['path'], csv_headers)
    
    if not records:
        raise ValueError("No data loaded. Check input file.")

    if kind is DatasetKind.TRAINING:        
        dataset = Trainingset(records, dataset_info['task'], dataset_info.get('tox_map' ))
    else:
        dataset = Testset(records, dataset_info['task'], dataset_info.get('tox_map' ))
        
    logger.info(f" Loaded {len(dataset)} structures")
    return dataset


def compatibility_check(trainingset_or_model: Trainingset | MAG, testset: Testset):
    if testset.task is None:  # blind testset
        return True
    if trainingset_or_model.task != testset.task:
        return False
    if trainingset_or_model.task != 'binary_classification':
        return True
    else:
        tox_map = trainingset_or_model.tox_map
        return all(g.label in tox_map for g in testset.graphs)

    
def train(trainingset: Trainingset, validation_set: Testset | None = None) -> MAG:    
    ### Reproducibility
    # Should I end the deterministic behaviour after training?
    configure_reproducibility(use_deterministic=(trainingset.task == 'binary_classification'))

    ### DEBUG
    logger.debug(parameter_summary())

    ### Sanity check
    if validation_set and not compatibility_check(trainingset, validation_set):
        raise ValueError("Training and validation sets are incompatible")

    ### Train
    logger.info("\nTraining...")
    trainer = Trainer(trainingset.task, trainingset.tox_map)
    model = MAG(DEVICE)
    trainer.train(model, trainingset, val_set=validation_set)

    ### Calibration (for Explainer)
    logger.info("\nCalibrating...")
    trainer.calibrate(model, trainingset)

    logger.info("\nTraining completed.")

    # DEBUG
    # save(model, trainingset.task + "_model_RAND15.pt")

    return model


def test(testset: Testset, model: MAG) -> None:   
    ### Sanity check
    if not compatibility_check(model, testset):
        raise ValueError("Model and testset are incompatible")

    logger.info("\nTesting...")
    trainer = Trainer(model.task, model.tox_map)
    trainer.eval(model, testset, flag="Test")


def GUI_explain(model: MAG, testset: Testset):
    explainers = [cls(model.calibration_data) for cls in EXPLAINERS]
    streams = (e.explain(model, testset) for e in explainers)
    for explanations in zip(*streams):
        payload = {}
        for e, (graph, attributions) in zip(explainers, explanations):
            payload[e.name] = {
                "image": "data:image/png;base64," + base64.b64encode(
                    e.depict(graph, attributions)).decode(),
                "prediction": testset.logits[graph.idx],
                **e.extras(),
                "edges": [{"name": f"edge{bond_index}", "weight": float(weight)}
                            for bond_index, weight in enumerate(attributions.tolist())],
            }
        yield payload


def _main_loop(train_info, test_info, csv_headers, model_name=None):
    
    if not model_name:  # Train model

        ### Training set
        trainingset = load_dataset(train_info, csv_headers, kind=DatasetKind.TRAINING)

        ### Load validation set (optional)
        # validation_set = None
        # validation_set = load_dataset(test_info, csv_headers, kind=DatasetKind.VALIDATION)

        ### Train model
        model = train(trainingset, validation_set=None)

        ## Statistics on Training set
        # logger.info("\nEvaluating on training set...")
        # trainer.eval(model, trainingset, flag="Train")

        ### Save model
        # model_name = "T4_MUTA_HINGE(-1,1)_100e.pt"
        # save(model, model_name)
        # model = load(model_name)

    else:  # Load saved model
        model = load(model_name)

    ### Test
    test_info['tox_map'] = model.tox_map  # otherwise I must set graph targets upon train/eval and not upon construction
    testset = load_dataset(test_info, csv_headers, kind=DatasetKind.TEST)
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

        explainers = [cls(model.calibration_data) for cls in EXPLAINERS]
        streams = (e.explain(model, testset) for e in explainers)
        intensity = 1.0
        for explanations in zip(*streams):
            while True:
                for e, (graph, attributions) in zip(explainers, explanations):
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

    csv_headers = datasets.logp_headers
    trainingset_info, testset_info = datasets.logp_train, datasets.logp_test
    # csv_headers = datasets.muta_headers
    # trainingset_info, testset_info = datasets.muta_train, datasets.muta_test

    model_name = None
    model_name = 'T4_LOGp_100e.pt'
    # model_name = 'T4_MUTA_HINGE(-1,1)_100e.pt'

    # logger.debug("CV, MUTA, early stop")

    start_time = time.time()
    # crossvalidation(trainingset_info, DEVICE)
    _main_loop(trainingset_info, testset_info, csv_headers, model_name)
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
