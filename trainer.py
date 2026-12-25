import time
import torch

from copy import deepcopy  # early stop
from dataclasses import dataclass

from statistics import AccuracyTracker, R2Tracker

from logging_config import getLogger
logger = getLogger(__name__)  # INFO


EVAL_BATCH_SIZE = {'cpu': 8, 'cuda': 64}  # Optimal batch size for speed/memory tradeoff

# DEBUG: globals even if they should belong to EarlyStop,
# (just to allow validation without stopper)
MAX_STEPS = 5*10**4
VAL_STEPS_FRACTION = 0.02  # Validate every val_steps_fraction of the max_steps budget


@dataclass(frozen=True)
class TrainConfig:
    lr: float = 1e-4
    # 'weight_decay': 1e-5,
    batch_size: int = 32
    epochs: int = 100
    early_stop: bool = False
    max_steps: int = MAX_STEPS  # DEBUG: the GUI uses it to compute a default epoch value


class Trainer:

    def __init__(self, binary_map=None, config: TrainConfig | None = None):
        self.config = config or TrainConfig() 
        self.optim = None
        if binary_map:
            low, high = sorted(binary_map.values())
            self.criterion = BinaryHingeLoss(low, high)
            self.tracker = AccuracyTracker(binary_map)
        else:  # regression
            self.criterion = torch.nn.MSELoss()  # Mean Squared Error
            self.tracker =  R2Tracker()
        
    def _train(self, model, loader):
        model.train()  # set training mode
        total_loss = 0
        total = 0
        for batch in loader:
            batch = batch.to(model.device)
            logits = model(batch)  # Forward pass
            targets = batch.y
            loss = self.criterion(logits, targets)  # Calculate loss
            self.optim.zero_grad(); loss.backward(); self.optim.step()  # Learning step
            total_loss += loss.item() * batch.num_graphs
            total += batch.num_graphs
        return total_loss / total  # mean loss

    def _eval(self, model, loader, return_statistics=True):
        model.eval()  # set evaluation mode
        total_loss = 0
        total = 0
        logit_list = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(model.device)
                logits = model(batch)
                logit_list.extend(logits.detach().cpu().tolist())
                if not return_statistics:
                    continue
                targets = batch.y
                loss = self.criterion(logits, targets)
                total_loss += loss.item() * batch.num_graphs
                total += batch.num_graphs
        if not return_statistics:
            return logit_list, None
        return logit_list, total_loss / total  # mean loss

    def train(self, model, trainingset, val_set=None):
        cfg = self.config
        self.optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
        max_epochs = max(1, MAX_STEPS * cfg.batch_size // len(trainingset))
        if val_set and cfg.early_stop:
            epochs = max_epochs
        else:
            epochs = cfg.epochs

        # Configuration of validation + early stop
        val_interval = stopper = None
        if val_set: # DEBUG: allowing a validation set without early stopping....
            val_interval = max(1, round(max_epochs * VAL_STEPS_FRACTION))
            if cfg.early_stop:
                stopper = EarlyStop()

        logger.debug(f"Val interval: {val_interval}")  # DEBUG
        logger.debug(f"Max epochs: {max_epochs}")  # DEBUG

        # Training loop
        trainingset.set_target(model.binary_map)
        loader = trainingset.get_loader(batch_size=cfg.batch_size, is_train=True)
        start_time = time.time()
        for epoch in range(1, epochs + 1):
            loss = self._train(model, loader)
            logger.info(f" Epoch {epoch}: Loss {loss:.3f}   ({time.time() - start_time:.0f}s)")

            # Validation + early stop
            if val_interval and epoch % val_interval == 0:
                metric = self.eval(model, val_set, flag='Validation')
                if stopper and stopper.check(metric, model, epoch):
                    stopper.restore(model)
                    logger.info(f" EARLY STOP: best model epoch {stopper.best_epoch}")
                    break

    def eval(self, model, testset, flag):
        if not testset.is_blind:
            testset.set_target(model.binary_map)
            return_statistics = True
        else:
            return_statistics = False
        loader = testset.get_loader(batch_size=EVAL_BATCH_SIZE[model.device.type])
        logits, loss = self._eval(model, loader, return_statistics)
        testset.logits = logits  # Store predictions
        if return_statistics:
            # Track progress
            targets = [g.y.item() for g in testset.graphs]  # loader is unshuffled: logits and graphs same order
            self.tracker.init()
            self.tracker.update(logits, targets)
            # logger.info(f" Predictions: {self.tracker.stats[-1]['predictions']}")  # DEBUG
            metric = self.tracker.metric()
            logger.info(f"> {flag}: Loss {loss:.3f}  Metric {metric:.3f}")
            return metric
        else:
            logger.info(f"> {flag}: Done (blind test)")
    
    def calibrate(self, model, trainingset):
        from explainer import _to_undirected
        model.track_attention()
        loader = trainingset.get_loader(batch_size=EVAL_BATCH_SIZE[model.device.type])
        logits, loss = self._eval(model, loader)
        self.tracker.init()
        self.tracker.update(logits, [g.y.item() for g in trainingset.graphs])
        # _attention_store is aligned with the dataset because the calibration loader does not shuffle.
        assert len(trainingset.graphs) == len(model._attention_store)
        attn_factors = []
        for graph, attention in zip(trainingset.graphs, model._attention_store):
            assert attention.numel() == graph.edge_index.size(1)  # store in sync with this graph
            undirected = _to_undirected(graph, attention)
            attn_factors.append(undirected.max() * undirected.numel())
        attn_factors = torch.stack(attn_factors)
        model.track_attention(enable=False)
        logit_tensor = torch.tensor(logits)
        calibration_data = {
            "attn_factor_mean": attn_factors.mean().item(),
            "attn_factor_std": attn_factors.std().item(),
            "logit_mean": logit_tensor.mean().item(),
            "logit_std": logit_tensor.std().item(),
            "logit_min": logit_tensor.min().item(),
            "logit_max": logit_tensor.max().item(),
        }

        metric = self.tracker.metric()
        logger.info(f" Train: Loss {loss:.3f}  Metric {metric:.3f}")
        return calibration_data


class EarlyStop:
    # max_steps = 5*10**4
    # val_steps_fraction = 0.02  # Validate every val_steps_fraction of the max_steps budget
    patience = 5
    min_delta = 0

    def __init__(self):
        self.best_state = None
        self.best_metric = -float("inf")
        self.best_epoch = None
        self.counter = 0

    def check(self, metric, model, epoch):
        if metric > self.best_metric + self.min_delta:
            self.best_metric = metric
            self.best_state = deepcopy(model.state_dict())
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


# Custom Hinge that handles the injected neutral target (midpoint of the binary values)
class BinaryHingeLoss(torch.nn.Module):
    def __init__(self, low, high):
        super().__init__()
        self.mid = (low + high) / 2
        self.half = (high - low) / 2

    def forward(self, pred, target):
        injected = (target == self.mid)
        hinge_loss = torch.clamp(
            self.half - (target - self.mid) * (pred - self.mid) / self.half, min=0)
        neutral_loss = (pred - self.mid).abs()
        return torch.where(injected, neutral_loss, hinge_loss).mean()

# # Custom Hinge in the {0,1} space (not {-1,+1})
# class BinaryHingeLoss(torch.nn.Module):
#     def forward(self, pred, target):
#         injected_mask = (target == 0.5)
#         hinge_loss = target * torch.clamp(1 - pred, min=0) \
#                     + (1 - target) * torch.clamp(pred, min=0)
#         neutral_loss = (pred - 0.5).abs()
#         return torch.where(injected_mask, neutral_loss, hinge_loss).mean()