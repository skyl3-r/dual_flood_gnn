import torch
import math

from loss import GlobalMassConservationLoss, LocalMassConservationLoss
from data import FloodEventDataset
from torch import Tensor
from utils import LossScaler, physics_utils
from typing import Optional, Tuple

from .base_trainer import BaseTrainer

class PhysicsInformedTrainer(BaseTrainer):
    def __init__(self,
                 use_global_loss: bool = False,
                 global_mass_loss_scale: float = 1.0,
                 global_mass_loss_weight: float = 1.0,
                 use_local_loss: bool = False,
                 local_mass_loss_scale: float = 1.0,
                 local_mass_loss_weight: float = 1.0,
                 local_mass_loss_weights_per_resolution=None,
                 *args,
                 **kwargs):
        super().__init__(*args, **kwargs)
        ds: FloodEventDataset = self.dataloader.dataset
        self.requires_hierarchy = getattr(self.model, 'requires_hierarchy', False)
        num_hierarchy_levels = self.model.num_hierarchy_levels if self.requires_hierarchy else 0
        if local_mass_loss_weights_per_resolution is None:
            weights = [1.0 if use_local_loss else 0.0] + [0.0] * num_hierarchy_levels
        else:
            weights = [float(w) for w in local_mass_loss_weights_per_resolution]
        if any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError('local_mass_loss_weights_per_resolution must be finite and non-negative')
        expected_weight_count = num_hierarchy_levels + 1
        if len(weights) != expected_weight_count:
            raise ValueError(
                'local_mass_loss_weights_per_resolution must have one entry for the fine graph '
                'and one per coarse hierarchy level '
                f'(expected {expected_weight_count}, got {len(weights)}).'
            )
        self.local_mass_loss_weights_per_resolution = weights
        self.use_coarse_local_loss = any(w > 0 for w in weights[1:])
        if self.use_coarse_local_loss and not self.requires_hierarchy:
            raise ValueError('Coarse local mass loss requires a hierarchical model.')
        if use_local_loss and not any(weight > 0 for weight in weights):
            raise ValueError(
                'use_local_mass_loss is enabled, but all '
                'local_mass_loss_weights_per_resolution entries are zero.'
            )
        use_local_loss = use_local_loss or any(weight > 0 for weight in weights)
        self.use_physics_loss = use_global_loss or use_local_loss
        self.use_global_loss = use_global_loss
        self.use_local_loss = use_local_loss
        self.latest_coarse_local_loss = torch.tensor(0.0)
        self.latest_coarse_local_losses = {}
        self.latest_fine_local_loss = torch.tensor(0.0)
        self.latest_scaled_local_loss_components = {}
        self.delta_t = ds.timestep_interval

        if self.use_global_loss:
            self.global_loss_func = GlobalMassConservationLoss(
                mode='train',
                normalizer=ds.normalizer,
                is_normalized=ds.is_normalized,
                delta_t=self.delta_t
            )
            self.global_loss_scaler = LossScaler(initial_scale=global_mass_loss_scale)
            self.global_mass_loss_weight = global_mass_loss_weight

        if self.use_local_loss:
            self.local_loss_func = LocalMassConservationLoss(
                mode='train',
                normalizer=ds.normalizer,
                is_normalized=ds.is_normalized,
                delta_t=self.delta_t,
            )
            self.local_loss_scaler = LossScaler(initial_scale=local_mass_loss_scale)
            self.local_mass_loss_weight = local_mass_loss_weight

    def _get_physics_loss(self, *args, **kwargs) -> Tuple[Tensor, Tensor]:
        '''
        Compute and return the physics loss.

        Parameters:
            epoch (int): Current epoch number. Used for dynamic loss scaling.
            pred (Tensor): Predicted node values at current timestep.
            prev_node_pred (Tensor): Predicted node values at previous timestep.
            prev_edge_pred (Tensor): Predicted edge values at previous timestep.
            basis_loss (Tensor): The basis loss (e.g., prediction loss) to scale against.
            batch: The current data batch.
            current_timestep (Optional[int]): Current timestep index if training in autoregressive setting.
        '''
        if not self.use_global_loss and not self.use_local_loss:
            raise ValueError("At least one of global or local physics loss must be enabled.")

        global_physics_loss = torch.tensor(0.0)
        if self.use_global_loss:
            global_physics_loss = self._get_global_mass_loss(*args, **kwargs)

        local_physics_loss = torch.tensor(0.0)
        if self.use_local_loss:
            local_physics_loss = self._get_local_mass_loss(*args, **kwargs)

        return global_physics_loss, local_physics_loss

    def _get_global_mass_loss(self,
                              epoch: int,
                              pred: Tensor,
                              prev_node_pred: Tensor,
                              prev_edge_pred: Tensor,
                              basis_loss: Tensor,
                              batch,
                              current_timestep: Optional[int] = None) -> Tensor:
        total_rainfall = physics_utils.get_total_rainfall(batch, current_timestep)
        global_physics_loss = self.global_loss_func(pred, prev_node_pred, prev_edge_pred, total_rainfall, batch)
        global_physics_loss = self._scale_global_mass_loss(epoch, basis_loss, global_physics_loss)
        return global_physics_loss

    def _get_local_mass_loss(self,
                             epoch: int,
                             pred: Tensor,
                             prev_node_pred: Tensor,
                             prev_edge_pred: Tensor,
                             basis_loss: Tensor,
                             batch,
                             current_timestep: Optional[int] = None) -> Tensor:
        rainfall = physics_utils.get_rainfall(batch, current_timestep)
        fine_local_loss = self.local_loss_func(pred, prev_node_pred, prev_edge_pred, rainfall, batch)
        fine_weight = self.local_mass_loss_weights_per_resolution[0]
        local_physics_loss = fine_weight * fine_local_loss
        self.latest_fine_local_loss = fine_local_loss
        self.latest_coarse_local_loss = local_physics_loss.new_zeros(())
        self.latest_coarse_local_losses = {}
        resolution_components = {0: fine_weight * fine_local_loss}
        if self.use_coarse_local_loss:
            signed_residual = self.local_loss_func.signed_node_residuals(
                pred, prev_node_pred, prev_edge_pred, rainfall, batch
            )
            residuals_by_resolution = self.local_loss_func.pool_signed_residuals_by_resolution(
                signed_residual, batch
            )
            if len(residuals_by_resolution) != len(self.local_mass_loss_weights_per_resolution):
                raise ValueError(
                    'Hierarchy residual resolutions do not match '
                    'local_mass_loss_weights_per_resolution: '
                    f'expected {len(self.local_mass_loss_weights_per_resolution)}, '
                    f'got {len(residuals_by_resolution)}.'
                )
            for level in range(len(self.local_mass_loss_weights_per_resolution) - 1):
                residual = residuals_by_resolution[level + 1]
                raw_level_loss = residual.abs().sum()
                configured_weight = self.local_mass_loss_weights_per_resolution[level + 1]
                weighted_level_loss = configured_weight * raw_level_loss
                if configured_weight > 0:
                    self.latest_coarse_local_losses[level] = raw_level_loss
                    self.latest_coarse_local_loss = self.latest_coarse_local_loss + weighted_level_loss
                resolution_components[level + 1] = weighted_level_loss
            local_physics_loss = local_physics_loss + self.latest_coarse_local_loss
        for resolution in range(1, len(self.local_mass_loss_weights_per_resolution)):
            resolution_components.setdefault(resolution, fine_local_loss.new_zeros(()))
        local_physics_loss = self._scale_local_mass_loss(epoch, basis_loss, local_physics_loss)
        # The combined term above is the only value used to update the dynamic
        # scaler. These component values use the resulting scale without
        # updating its history again, and therefore sum to the objective term.
        multiplier = 1.0 if epoch < self.num_epochs_dyn_loss else self.local_mass_loss_weight
        self.latest_scaled_local_loss_components = {
            f'resolution_{resolution}': self.local_loss_scaler.scale_loss(value) * multiplier
            for resolution, value in resolution_components.items()
        }
        return local_physics_loss

    def _log_epoch_physics_loss(self, global_mass_epoch_loss: float, local_mass_epoch_loss: float):
        if self.use_global_loss:
            self.training_stats.log(f'\tGlobal Physics Loss: {global_mass_epoch_loss:.4e}')
            self.training_stats.add_loss_component('global_physics_loss', global_mass_epoch_loss)

        if self.use_local_loss:
            self.training_stats.log(f'\tWeighted Local Physics Loss (total): {local_mass_epoch_loss:.4e}')
            self.training_stats.add_loss_component('weighted_local_physics_loss_total', local_mass_epoch_loss)

# ========= Methods for scaling losses =========

    def _scale_global_mass_loss(self, epoch: int, basis_loss: Tensor, global_mass_loss: Tensor) -> Tensor:
        if epoch < self.num_epochs_dyn_loss:
            self.global_loss_scaler.add_epoch_loss_ratio(basis_loss, global_mass_loss)
            scaled_global_physics_loss = self.global_loss_scaler.scale_loss(global_mass_loss)
        else:
            scaled_global_physics_loss = self.global_loss_scaler.scale_loss(global_mass_loss) * self.global_mass_loss_weight
        return scaled_global_physics_loss

    def _scale_local_mass_loss(self, epoch: int, basis_loss: Tensor, local_mass_loss: Tensor) -> Tensor:
        if epoch < self.num_epochs_dyn_loss:
            self.local_loss_scaler.add_epoch_loss_ratio(basis_loss, local_mass_loss)
            scaled_local_physics_loss = self.local_loss_scaler.scale_loss(local_mass_loss)
        else:
            scaled_local_physics_loss = self.local_loss_scaler.scale_loss(local_mass_loss) * self.local_mass_loss_weight
        return scaled_local_physics_loss

    def _update_loss_scaler_for_epoch(self, epoch: int):
        if epoch < self.num_epochs_dyn_loss:
            if self.use_global_loss:
                self.global_loss_scaler.update_scale_from_epoch()
                self.training_stats.log(f'\tAdjusted Global Mass Loss Weight to {self.global_loss_scaler.scale:.4e}')
            if self.use_local_loss:
                self.local_loss_scaler.update_scale_from_epoch()
                self.training_stats.log(f'\tAdjusted Local Mass Loss Weight to {self.local_loss_scaler.scale:.4e}')

    def _add_scaled_physics_loss_history(self):
        if self.use_global_loss:
            self.training_stats.add_additional_info('global_scaled_loss_ratios', self.global_loss_scaler.scaled_loss_ratio_history)

        if self.use_local_loss:
            self.training_stats.add_additional_info('local_scaled_loss_ratios', self.local_loss_scaler.scaled_loss_ratio_history)
            self.training_stats.add_additional_info('local_loss_final_scale', self.local_loss_scaler.scale)
