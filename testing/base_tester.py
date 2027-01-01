import os
import time
import numpy as np
import torch

from torch.nn import Module
from data import FloodEventDataset
from utils import Logger
from utils.validation_stats import ValidationStats
from typing import List, Optional

class BaseTester:
    def __init__(self,
                 model: Module,
                 dataset: FloodEventDataset,
                 rollout_start: int = 0,
                 rollout_timesteps: Optional[int] = None,
                 include_physics_loss: bool = True,
                 physics_loss_config: Optional[dict] = None,
                 logger: Logger = None,
                 device: str = 'cpu'):
        self.model = model
        self.dataset = dataset
        self.rollout_start = rollout_start
        self.rollout_timesteps = rollout_timesteps
        self.include_physics_loss = include_physics_loss
        self.physics_loss_config = physics_loss_config or {}
        self.logger = logger
        self.device = device
        self.events_validation_stats: List[ValidationStats] = []

        self.log = print
        if logger is not None and hasattr(logger, 'log'):
            self.log = logger.log

        # Get sliding window indices
        previous_timesteps = dataset.previous_timesteps
        sliding_window_length = previous_timesteps + 1

        target_nodes_idx = dataset.DYNAMIC_NODE_FEATURES.index(dataset.NODE_TARGET_FEATURE)
        self.start_node_target_idx = dataset.num_static_node_features + (target_nodes_idx * sliding_window_length)
        self.end_node_target_idx = self.start_node_target_idx + sliding_window_length

        target_edges_idx = dataset.DYNAMIC_EDGE_FEATURES.index(dataset.EDGE_TARGET_FEATURE)
        self.start_edge_target_idx = dataset.num_static_edge_features + (target_edges_idx * sliding_window_length)
        self.end_edge_target_idx = self.start_edge_target_idx + sliding_window_length

    def test(self):
        raise NotImplementedError("Subclasses should implement this method.")

    def _forward_model_timed(
        self,
        x,
        edge_index,
        edge_attr,
        hierarchy,
        validation_stats: ValidationStats,
        model_warmed_up: bool,
    ):
        """Run one timed forward, warming the model once per event first."""
        def model_forward():
            if getattr(self.model, 'requires_hierarchy', False):
                return self.model(x, edge_index, edge_attr, hierarchy=hierarchy)
            return self.model(x, edge_index, edge_attr)

        if not model_warmed_up:
            self._synchronize_device()
            model_forward()
            self._synchronize_device()
            model_warmed_up = True

        self._synchronize_device()
        forward_start = time.perf_counter()
        predictions = model_forward()
        self._synchronize_device()
        validation_stats.add_model_forward_time(time.perf_counter() - forward_start)
        return predictions, model_warmed_up

    def _synchronize_device(self):
        if torch.device(self.device).type == 'cuda':
            torch.cuda.synchronize(self.device)

    def _get_cell_thresholds(self, graph) -> np.ndarray:
        area_nodes_idx = self.dataset.STATIC_NODE_FEATURES.index('area')
        area = graph.x[:, area_nodes_idx].clone()
        if self.dataset.is_normalized:
            area = self.dataset.normalizer.denormalize('area', area)
        non_boundary_nodes_mask = ~graph.boundary_nodes_mask
        area = area[non_boundary_nodes_mask, None]
        threshold_per_cell = area * 0.05 # 5% of cell area
        return threshold_per_cell

    def get_avg_node_rmse(self) -> float:
        rmses = [stat.get_avg_rmse() for stat in self.events_validation_stats]
        return np.mean(rmses) if rmses else 0.0

    def get_avg_node_mae(self) -> float:
        maes = [stat.get_avg_mae() for stat in self.events_validation_stats]
        return np.mean(maes) if maes else 0.0

    def get_avg_node_nse(self) -> float:
        nses = [stat.get_avg_nse() for stat in self.events_validation_stats]
        return np.mean(nses) if nses else 0.0

    def get_avg_edge_rmse(self) -> float:
        edge_rmses = [stat.get_avg_edge_rmse() for stat in self.events_validation_stats]
        return np.mean(edge_rmses) if edge_rmses else 0.0

    def get_avg_edge_mae(self) -> float:
        edge_maes = [stat.get_avg_edge_mae() for stat in self.events_validation_stats]
        return np.mean(edge_maes) if edge_maes else 0.0

    def get_avg_edge_nse(self) -> float:
        edge_nses = [stat.get_avg_edge_nse() for stat in self.events_validation_stats]
        return np.mean(edge_nses) if edge_nses else 0.0

    def get_avg_abs_global_mass_loss(self) -> float:
        losses = [abs(stat.get_total_global_mass_loss()) for stat in self.events_validation_stats]
        return np.mean(losses) if losses else 0.0

    def get_avg_abs_raw_local_residual_signed_net_selected_nodes(self) -> float:
        losses = [abs(stat.get_total_raw_local_residual_signed_net()) for stat in self.events_validation_stats]
        return np.mean(losses) if losses else 0.0

    def get_avg_raw_local_residual_l1(self, resolution: int) -> float:
        losses = [stat.get_total_raw_local_residual_l1(resolution) for stat in self.events_validation_stats]
        return np.mean(losses) if losses else 0.0

    def get_avg_weighted_local_physics_loss_total(self) -> float:
        totals = [sum(stat.weighted_local_physics_loss_total_lists) for stat in self.events_validation_stats
                  if stat.weighted_local_physics_loss_total_lists]
        return float(np.mean(totals)) if totals else 0.0

    def get_avg_weighted_local_physics_loss_resolution(self, resolution: int) -> float:
        totals = [sum(stat.weighted_local_physics_loss_by_resolution.get(resolution, []))
                  for stat in self.events_validation_stats]
        return float(np.mean(totals)) if totals else 0.0

    def save_stats(self, output_dir: str, stats_filename_prefix: Optional[str] = None):
        for event_idx, run_id in enumerate(self.dataset.event_run_ids):
            validation_stats = self.events_validation_stats[event_idx]
            saved_metrics_path = os.path.join(output_dir, f'{stats_filename_prefix}_runid_{run_id}_test_metrics.npz')
            validation_stats.save_stats(saved_metrics_path)
