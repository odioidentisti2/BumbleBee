import time
import torch
from statistics import AccuracyTracker, R2Tracker
from parameters import OPTIMAL_BATCH_SIZE, train_params as PARAMS
from copy import deepcopy  # early stop

from logging_config import getLogger
logger = getLogger(__name__)  # INFO


class Trainer:

    def __init__(self, task, device):
        self.device = device
        self.task = task
        self.optim = None
        if self.task == 'binary_classification':
            self.criterion = BinaryHingeLoss()
            self.tracker = AccuracyTracker()
        else:  # regression
            self.criterion = torch.nn.MSELoss()  # Mean Squared Error
            self.tracker =  R2Tracker()
        
    def _train(self, model, loader):
        model.train()  # set training mode
        total_loss = 0
        total = 0
        for batch in loader:
            batch = batch.to(self.device)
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
                batch = batch.to(self.device)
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
        model.task, model.tox_map = trainingset.task, trainingset.tox_map
        trainingset.set_target(model.tox_map)
        self.optim = torch.optim.AdamW(model.parameters(), lr=PARAMS['lr'])
        if PARAMS['early_stop']:
            max_epochs = max(1, PARAMS['max_steps'] * PARAMS['train_batch_size'] // len(trainingset))  # DEBUG (does not reach max_steps)
        else:
            max_epochs = 100

        # Configuration of validation + early stop
        val_interval = stopper = None
        if val_set:
            val_interval = 5  # max(1, round(max_epochs / 100))  # DEBUG
            if PARAMS['early_stop']:
                val_interval = max(1, round(max_epochs / 100))  # DEBUG
                stopper = EarlyStop()

        # Training loop
        loader = trainingset.get_loader(batch_size=PARAMS['train_batch_size'], is_train=True)
        start_time = time.time()
        for epoch in range(1, max_epochs + 1):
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
        if not testset.blind:
            testset.set_target(model.tox_map)
        loader = testset.get_loader(batch_size=OPTIMAL_BATCH_SIZE[self.device.type])
        logits, loss = self._eval(model, loader, return_statistics=(not testset.blind))
        testset.logits = logits  # Store predictions
        if not testset.blind:
            # Record progress (loader is unshuffled: logits and graphs share their order)
            targets = [g.y.item() for g in testset.graphs]
            self.tracker.init()
            self.tracker.update(logits, targets)
            # logger.info(f" Predictions: {self.tracker.stats[-1]['predictions']}")  # DEBUG
            metric = self.tracker.metric()
            logger.info(f"> {flag}: Loss {loss:.3f}  Metric {metric:.3f}")
            return metric
        else:
            logger.info(f"> {flag}: Done (blind test).")
    
    def calibrate(self, model, trainingset):
        from explainer import _to_undirected
        model.track_attention()
        loader = trainingset.get_loader(batch_size=OPTIMAL_BATCH_SIZE[self.device.type])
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
        model.calibration_data = {
            "attn_factor_mean": attn_factors.mean().item(),
            "attn_factor_std": attn_factors.std().item(),
            "logit_mean": logit_tensor.mean().item(),
            "logit_std": logit_tensor.std().item(),
            "logit_min": logit_tensor.min().item(),
            "logit_max": logit_tensor.max().item(),
        }

        metric = self.tracker.metric()
        logger.info(f" Train: Loss {loss:.3f}  Metric {metric:.3f}")
        return model.calibration_data


class EarlyStop:
    def __init__(self):
        self.best_state = None
        self.best_metric = -float("inf")
        self.best_epoch = None
        self.counter = 0
        self.patience = 5
        self.min_delta = 0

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


# Custom Hinge that handles target=0.5 for baseline injection
class _BinaryHingeLoss(torch.nn.Module):
    def forward(self, pred, target):
        y = 2 * target - 1  # Convert {0,1} → {-1,+1}
        loss = torch.zeros_like(pred)
        mask_zero = (y == 0)  # target = 0.5 -> y = 0
        mask_nonzero = ~mask_zero
        loss[mask_zero] = pred[mask_zero].abs()  # Push injected samples toward 0       
        # loss[mask_zero] = (pred[mask_zero] + 1).abs()  # Push injected samples toward -1
        loss[mask_nonzero] = torch.clamp(1 - y[mask_nonzero] * pred[mask_nonzero], min=0)
        return loss.mean()

# Custom Hinge that pulls injected samples to the neutral point = 0.5 (baseline)
class BinaryHingeLoss(torch.nn.Module):
    def forward(self, pred, target):
        injected_mask = (target == 0.5)
        hinge_loss = target * torch.clamp(1 - pred, min=0) \
                    + (1 - target) * torch.clamp(pred, min=0)
        neutral_loss = (pred - 0.5).abs()
        return torch.where(injected_mask, neutral_loss, hinge_loss).mean()