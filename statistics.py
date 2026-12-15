from copy import deepcopy
import torch


class MetricTracker:
    """Base class for tracking metrics across multiple runs."""
    
    # Subclasses should override this
    values = {}
    
    def __init__(self):
        self.stats = []
        self.accumulate = False  # set True for cross-validation
        # self.values['logits'] = []  # DEBUG
        # self.values['targets'] = []  # DEBUG
    
    def init(self):
        """Start tracking a new run."""
        if not self.accumulate:
            self.stats.clear()
        self.stats.append(deepcopy(self.values))
    
    def update(self, logits, targets):
        """Record the current run's logits and targets (lists)."""
        stats = self.stats[-1]
        stats['logits'] = list(logits)  # DEBUG:
        stats['targets'] = list(targets)  # DEBUG

    # def logits(self, index=-1):  # DEBUG
    #     """Recorded logits of a run."""
    #     return self.stats[index]['logits']
    
    def metric(self, index=-1):
        """Compute metric for specific run. Default: last run."""
        pass
    
    def metrics(self):  # for cross-validation
        """Get metrics for all runs."""
        return [self.metric(i) for i in range(len(self.stats))]


class R2Tracker(MetricTracker):
    """Tracks R² (coefficient of determination) for regression tasks."""

    values = {}

    def metric(self, index=-1):
        run = self.stats[index]
        targets, logits = run['targets'], run['logits']
        n = len(targets)
        if n == 0:
            return 0
        targets_sum = sum(targets)
        ss_total = sum(t * t for t in targets) - targets_sum ** 2 / n
        ss_residual = sum((t - l) ** 2 for t, l in zip(targets, logits))
        return 1 - ss_residual / ss_total if ss_total != 0 else 0


class AccuracyTracker(MetricTracker):

    values = {}

    def __init__(self, binary_map):
        super().__init__()
        self.target_to_label = {v: k for k, v in binary_map.items()}  # value → class name
        low, high = sorted(self.target_to_label)
        self.low_label, self.high_label = self.target_to_label[low], self.target_to_label[high]
        self.mid = (low + high) / 2
        # self.values['labels'] = []  # DEBUG
        # self.values['predictions'] = []  # DEBUG

    def logit_to_label(self, value):
        return self.high_label if value > self.mid else self.low_label
    
    def update(self, logits, targets):
        super().update(logits, targets)
        self.stats[-1]['labels'] = [self.target_to_label[t] for t in targets]
        self.stats[-1]['predictions'] = [self.logit_to_label(l) for l in logits]

    def metric(self, index=-1):
        run = self.stats[index]
        preds, labels = run['predictions'], run['labels']
        return sum(p == l for p, l in zip(preds, labels)) / len(labels)


class CVTracker:
    
    def __init__(self):
        self.fold_results = []
    
    def add_fold(self, fold_metrics):
        self.fold_results.append(fold_metrics)
    
    def compute_statistics(self):
        num_epochs = len(self.fold_results[0])
        
        # Compute mean per epoch across folds
        epoch_means = []
        for epoch_idx in range(num_epochs):
            epoch_values = [fold[epoch_idx] for fold in self.fold_results]
            epoch_means.append(sum(epoch_values) / len(epoch_values))
        
        # Find best epoch
        best_epoch_idx = max(range(len(epoch_means)), key=lambda i: epoch_means[i])
        best_epoch = (best_epoch_idx + 1) * 5
        
        # Get metrics at best epoch across all folds
        metrics_at_best = [fold[best_epoch_idx] for fold in self.fold_results]
        mean_metric = sum(metrics_at_best) / len(metrics_at_best)
        std_metric = (
            sum((x - mean_metric)**2 for x in metrics_at_best) / len(metrics_at_best)
        ) ** 0.5
        
        return {
            'best_epoch': best_epoch,
            'best_epoch_index': best_epoch_idx,
            'mean': mean_metric,
            'std': std_metric,
            'fold_metrics': metrics_at_best,
            'epoch_means': epoch_means
        }
    
    # def summary(self):
    #     stats = self.compute_statistics()
        
    #     make_header(f"CV RESULTS (Epoch {stats['best_epoch']})")
    #     print(f"Test metric:   {stats['mean']:.3f} ± {stats['std']:.3f}")
    #     print(f"\nIndividual fold metrics: {[f'{m:.3f}' for m in stats['fold_metrics']]}")
        
    #     make_header("MEAN METRICS ACROSS ALL EPOCHS")
    #     for epoch_idx, mean_val in enumerate(stats['epoch_means']):
    #         epoch_num = (epoch_idx + 1) * 5
    #         marker = " ← BEST" if epoch_idx == stats['best_epoch_index'] else ""
    #         print(f"Epoch {epoch_num:3d}: {mean_val:.3f}{marker}")

    def summary(self):
        stats = self.compute_statistics()
        lines = [
            f"{'=' * 50}",
            f"CV RESULTS (Epoch {stats['best_epoch']})",
            f"{'=' * 50}",
            f"Test metric:   {stats['mean']:.3f} ± {stats['std']:.3f}",
            "\nIndividual fold metrics: "
            f"{[f'{m:.3f}' for m in stats['fold_metrics']]}",
            f"\n\n{'=' * 50}",
            "MEAN METRICS ACROSS ALL EPOCHS",
            f"{'=' * 50}",
        ]

        for epoch_idx, mean_val in enumerate(stats["epoch_means"]):
            epoch_num = (epoch_idx + 1) * 5
            marker = " ← BEST" if epoch_idx == stats["best_epoch_index"] else ""
            lines.append(f"Epoch {epoch_num:3d}: {mean_val:.3f}{marker}")

        return '\n\n' + '\n'.join(lines)


# def cv_output(fold_results):
#     """Compute and print cross-validation statistics."""
#     num_epochs = len(fold_results[0])

#     # Compute mean per epoch index
#     mean_metrics = []
#     for i in range(num_epochs):
#         vals = [v[i] for v in fold_results]
#         mean_metrics.append(sum(vals) / len(vals))

#     best_idx = max(range(len(mean_metrics)), key=lambda i: mean_metrics[i])
#     best_epoch = (best_idx + 1) * 5

#     # Get metrics at best epoch
#     metrics_at_best = [v[best_idx] for v in fold_results]
#     mean_metric = sum(metrics_at_best) / len(metrics_at_best)
#     std_metric = (sum((x - mean_metric)**2 for x in metrics_at_best) / len(metrics_at_best)) ** 0.5

#     print(f"\n{'='*50}\nCROSS-VALIDATION RESULTS (Epoch {best_epoch})\n{'='*50}")
#     print(f"Test metric:   {mean_metric:.3f} ± {std_metric:.3f}")
#     print(f"\nIndividual fold metrics: {[f'{m:.3f}' for m in metrics_at_best]}")
    
#     # Print mean metrics across all epochs
#     print(f"\n{'='*50}\nMEAN METRICS ACROSS ALL EPOCHS\n{'='*50}")
#     for epoch_idx, mean_val in enumerate(mean_metrics):
#         epoch_num = (epoch_idx + 1) * 5
#         marker = " ← BEST" if epoch_idx == best_idx else ""
#         print(f"Epoch {epoch_num:3d}: {mean_val:.3f}{marker}")
