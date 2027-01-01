import torch

from data.dataset_normalizer import DatasetNormalizer
from numpy import ndarray
from torch import Tensor
from torch.nn import Module
from torch_geometric.utils import scatter
from typing import Dict, Tuple, Literal, Optional

from .loss_helper import get_orig_water_volume, get_orig_water_flow

class LocalMassConservationLoss(Module):
    '''
    Implements local mass conservation loss. Behavior changes depending on mode (train/test).
    During training, we take the absolute value of the loss to convert it to a convex function.
    During testing, we return the original signed values.
    '''
    def __init__(self,
                 mode: Literal['train', 'test'],
                 normalizer: DatasetNormalizer,
                 is_normalized: bool = True,
                 delta_t: int = 30):
        super(LocalMassConservationLoss, self).__init__()
        self.mode = mode
        self.normalizer = normalizer
        self.is_normalized = is_normalized
        self.delta_t = delta_t

    def forward(self,
                batch_node_pred: Tensor, # Normalized predicted water volume (t+1)
                batch_node_input: Tensor, # Normalized given water volume (t)
                batch_edge_input: Tensor, # Normalized given water flow w/ unmasked outflow (t)
                rainfall: Tensor, # Actual rainfall (not normalized), from local_mass_info
                databatch,
                node_filter_mask: Optional[Tensor] = None) -> Tensor:
        batch = databatch.batch
        edge_index = databatch.edge_index
        num_nodes = databatch.num_nodes
        num_graphs = databatch.num_graphs

        if node_filter_mask is None:
            # Default to using all non-boundary nodes
            node_filter_mask = ~databatch.boundary_nodes_mask

        # Get current total water volume (t)
        curr_water_volume = get_orig_water_volume(batch_node_input, self.normalizer, self.is_normalized, node_filter_mask)

        # Get next total water volume (t+1)
        next_water_volume = get_orig_water_volume(batch_node_pred, self.normalizer, self.is_normalized, node_filter_mask)

        # Get current water flow (t)
        water_flow = get_orig_water_flow(batch_edge_input, self.normalizer, self.is_normalized)
        total_inflow, total_outflow = self.get_batch_inflow_outflow(edge_index, water_flow, node_filter_mask, num_nodes)

        rainfall = rainfall[node_filter_mask]

        # Compute Local Mass Conservation
        delta_v = next_water_volume - curr_water_volume
        rf_volume = rainfall
        inflow_volume =  total_inflow * self.delta_t
        outflow_volume = total_outflow * self.delta_t

        local_volume_error = delta_v - inflow_volume + outflow_volume - rf_volume

        if self.mode == 'train':
            local_volume_error = torch.abs(local_volume_error)

        non_boundary_batch = batch[node_filter_mask]
        total_local_volume_error = scatter(local_volume_error, non_boundary_batch, reduce='sum', dim_size=num_graphs)

        if self.mode == 'train':
            local_loss = total_local_volume_error.mean()
        else:
            local_loss = total_local_volume_error.sum()

        return local_loss

    def signed_node_residuals(self, batch_node_pred: Tensor, batch_node_input: Tensor,
                              batch_edge_input: Tensor, rainfall: Tensor,
                              databatch) -> Tensor:
        """Return signed local conservation residuals before masking/reduction.

        Boundary-node residuals are set to zero, matching the existing local
        loss mask. Retaining signs here is essential: internal exchange between
        children cancels when residuals are summed into a parent region.
        """
        n = int(databatch.num_nodes)
        curr = batch_node_input
        nxt = batch_node_pred
        if self.is_normalized:
            curr = self.normalizer.denormalize('water_volume', curr)
            nxt = self.normalizer.denormalize('water_volume', nxt)
        curr = torch.relu(curr.reshape(n, -1)[:, 0])
        nxt = torch.relu(nxt.reshape(n, -1)[:, 0])

        flow = batch_edge_input
        if self.is_normalized:
            flow = self.normalizer.denormalize('face_flow', flow)
        flow = flow.reshape(-1)
        row, col = databatch.edge_index
        row, col = torch.cat([row, col]), torch.cat([col, row])
        directed_flow = torch.relu(torch.cat([flow, -flow]))
        inflow = scatter(directed_flow, col, dim=0, dim_size=n, reduce='sum')
        outflow = scatter(directed_flow, row, dim=0, dim_size=n, reduce='sum')
        rain = rainfall.reshape(n, -1)[:, 0]
        residual = (nxt - curr) - inflow * self.delta_t + outflow * self.delta_t - rain
        return residual.masked_fill(databatch.boundary_nodes_mask.bool(), 0.0)

    def pool_signed_residuals_by_resolution(self, signed_residual: Tensor, databatch) -> list[Tensor]:
        """Return signed residual vectors for the fine graph and each coarse level.

        Each hierarchy transition maps nodes from the immediately finer graph
        to its parent graph, so pooling must be recursive across transitions.
        """
        residuals = [signed_residual.reshape(-1)]
        hierarchy_levels = getattr(databatch, 'hierarchy_num_levels', None)
        if hierarchy_levels is None:
            return residuals

        residual = residuals[0]
        for level in range(int(hierarchy_levels.item())):
            cluster = getattr(databatch, f'hierarchy_{level}_cluster').long().reshape(-1)
            if cluster.numel() != residual.numel():
                raise ValueError(
                    f'hierarchy level {level} cluster has {cluster.numel()} entries, '
                    f'but the current residual has {residual.numel()} entries.'
                )
            parent_count = int(getattr(databatch, f'hierarchy_{level}_num_nodes').item())
            if cluster.numel() and (cluster.min().item() < 0 or cluster.max().item() >= parent_count):
                raise ValueError(
                    f'hierarchy level {level} cluster IDs must be in '
                    f'[0, {parent_count}); got min={cluster.min().item()}, '
                    f'max={cluster.max().item()}.'
                )

            residual = scatter(residual, cluster, dim=0, dim_size=parent_count, reduce='sum')
            parent_boundary = getattr(databatch, f'hierarchy_{level}_parent_boundary_mask', None)
            if parent_boundary is not None:
                parent_boundary = parent_boundary.bool().reshape(-1)
                if parent_boundary.numel() != parent_count:
                    raise ValueError(
                        f'hierarchy level {level} parent boundary mask has '
                        f'{parent_boundary.numel()} entries, expected {parent_count}.'
                    )
                residual = residual.masked_fill(parent_boundary, 0.0)
            residuals.append(residual)

        return residuals

    def get_batch_inflow_outflow(self,
                                 edge_index: Tensor,
                                 face_flow: Tensor,
                                 non_boundary_nodes_mask: ndarray,
                                 num_nodes: int) -> Tuple[Tensor, Tensor]:
        # Convert edge_index and face_flow to undirected w/ flipped edge features for inflow/outflow calculations
        row, col = edge_index[0], edge_index[1]
        row, col = torch.cat([row, col], axis=0), torch.cat([col, row], axis=0)
        edge_index = torch.stack([row, col], axis=0)
        face_flow = torch.cat([face_flow, -face_flow], axis=0)

        face_flow = torch.relu(face_flow) # Negative flow would just be opposite direction of positive flow; Can be ignored
        total_inflow = scatter(face_flow, edge_index[1], reduce='sum', dim_size=num_nodes)
        total_inflow = total_inflow[non_boundary_nodes_mask]
        total_outflow = scatter(face_flow, edge_index[0], reduce='sum', dim_size=num_nodes)
        total_outflow = total_outflow[non_boundary_nodes_mask]

        return total_inflow, total_outflow
