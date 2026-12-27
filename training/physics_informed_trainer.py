import torch
from torch_geometric.utils import scatter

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
                 coarse_local_mass_loss_weights=None,
                 *args,
                 **kwargs):
        super().__init__(*args, **kwargs)
        ds: FloodEventDataset = self.dataloader.dataset
        weights = [] if coarse_local_mass_loss_weights is None else [float(w) for w in coarse_local_mass_loss_weights]
        if any(w < 0 for w in weights):
            raise ValueError('coarse_local_mass_loss_weights must be non-negative')
        self.coarse_local_mass_loss_weights = weights
        self.use_coarse_local_loss = any(w > 0 for w in weights)
        if self.use_coarse_local_loss and not getattr(self.model, 'requires_hierarchy', False):
            raise ValueError('Coarse local mass loss requires a hierarchical model.')
        if self.use_coarse_local_loss and len(weights) != self.model.num_hierarchy_levels:
            raise ValueError(
                'coarse_local_mass_loss_weights must contain one weight per hierarchy level '
                f'(expected {self.model.num_hierarchy_levels}, got {len(weights)}).'
            )
        # Coarse residual pooling is built from fine residuals, so enabling it
        # also requires the fine local conservation term and its rainfall data.
        use_local_loss = use_local_loss or self.use_coarse_local_loss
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
        local_physics_loss = fine_local_loss
        self.latest_fine_local_loss = fine_local_loss
        self.latest_coarse_local_loss = local_physics_loss.new_zeros(())
        self.latest_coarse_local_losses = {}
        coarse_components = {}
        if self.use_coarse_local_loss:
            residual = self.local_loss_func.signed_node_residuals(
                pred, prev_node_pred, prev_edge_pred, rainfall, batch
            )
            per_level = []
            for level, configured_weight in enumerate(self.coarse_local_mass_loss_weights):
                cluster = getattr(batch, f'hierarchy_{level}_cluster').long()
                parent_count = int(getattr(batch, f'hierarchy_{level}_num_nodes').item())
                residual = scatter(residual, cluster, dim=0, dim_size=parent_count, reduce='sum')
                parent_boundary = getattr(batch, f'hierarchy_{level}_parent_boundary_mask', None)
                if parent_boundary is not None:
                    residual = residual.masked_fill(parent_boundary.bool(), 0.0)
                if configured_weight > 0:
                    level_loss = residual.abs().sum()
                    self.latest_coarse_local_losses[level] = level_loss
                    per_level.append((level, configured_weight, level_loss))
            if per_level:
                weight_sum = sum(weight for _, weight, _ in per_level)
                self.latest_coarse_local_loss = sum(
                    (weight / weight_sum) * value for _, weight, value in per_level
                )
                for level, weight, value in per_level:
                    coarse_components[level] = (weight / weight_sum) * value
                local_physics_loss = local_physics_loss + self.latest_coarse_local_loss
        local_physics_loss = self._scale_local_mass_loss(epoch, basis_loss, local_physics_loss)
        # The combined term above is the only value used to update the dynamic
        # scaler. These component values use the resulting scale without
        # updating its history again, and therefore sum to the objective term.
        multiplier = 1.0 if epoch < self.num_epochs_dyn_loss else self.local_mass_loss_weight
        self.latest_scaled_local_loss_components = {
            'fine': self.local_loss_scaler.scale_loss(fine_local_loss) * multiplier
        }
        for level, value in coarse_components.items():
            self.latest_scaled_local_loss_components[f'coarse_level_{level}'] = (
                self.local_loss_scaler.scale_loss(value) * multiplier
            )
        return local_physics_loss

    def _log_epoch_physics_loss(self, global_mass_epoch_loss: float, local_mass_epoch_loss: float):
        if self.use_global_loss:
            self.training_stats.log(f'\tGlobal Physics Loss: {global_mass_epoch_loss:.4e}')
            self.training_stats.add_loss_component('global_physics_loss', global_mass_epoch_loss)

        if self.use_local_loss:
            self.training_stats.log(f'\tLocal Physics Loss (combined): {local_mass_epoch_loss:.4e}')
            self.training_stats.add_loss_component('local_physics_loss', local_mass_epoch_loss)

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
