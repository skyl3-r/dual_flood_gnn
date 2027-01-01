"""Numerical checks for Approach 1 regional residual pooling."""

import unittest
from types import SimpleNamespace

import torch
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter

from loss.local_mass_conservation import LocalMassConservationLoss
from training.physics_informed_trainer import PhysicsInformedTrainer
from utils.validation_stats import ValidationStats


def make_batch(edge_index, num_nodes, rainfall=None, boundary=None, clusters=None):
    if rainfall is None:
        rainfall = torch.zeros(num_nodes)
    if boundary is None:
        boundary = torch.zeros(num_nodes, dtype=torch.bool)
    data = Data(
        edge_index=edge_index,
        boundary_nodes_mask=boundary,
        local_mass_info={"rainfall": rainfall.reshape(num_nodes, 1)},
        num_nodes=num_nodes,
    )
    if clusters is not None:
        data.hierarchy_num_levels = torch.tensor(len(clusters), dtype=torch.long)
        for level, cluster in enumerate(clusters):
            data[f"hierarchy_{level}_cluster"] = cluster
            data[f"hierarchy_{level}_num_nodes"] = torch.tensor(
                int(cluster.max().item()) + 1, dtype=torch.long
            )
    return Batch.from_data_list([data])


def make_trainer(local_loss, weights):
    # Exercise the trainer's actual regional pooling method without building a
    # dataloader, optimizer, or model.
    trainer = SimpleNamespace(
        local_loss_func=local_loss,
        use_coarse_local_loss=any(weight > 0 for weight in weights[1:]),
        local_mass_loss_weights_per_resolution=weights,
        latest_coarse_local_loss=torch.tensor(0.0),
        latest_coarse_local_losses={},
        local_loss_scaler=SimpleNamespace(scale_loss=lambda loss: loss),
        local_mass_loss_weight=1.0,
        num_epochs_dyn_loss=0,
        _scale_local_mass_loss=lambda epoch, basis, loss: loss,
    )
    return trainer


class CoarseLocalMassConservationTests(unittest.TestCase):
    def setUp(self):
        self.loss = LocalMassConservationLoss(
            mode="train", normalizer=None, is_normalized=False, delta_t=1
        )

    def test_internal_flow_cancels_and_regional_loss_uses_signed_residuals(self):
        # Flow 0->1 is internal to parent 0 and cancels there. Flow 1->2
        # crosses parents, leaving regional residuals +1 and -1.
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        batch = make_batch(
            edge_index, 3, clusters=[torch.tensor([0, 0, 1])]
        )
        current_volume = torch.zeros((3, 1))
        predicted_volume = torch.zeros((3, 1), requires_grad=True)
        face_flow = torch.tensor([[2.0], [1.0]])

        signed = self.loss.signed_node_residuals(
            predicted_volume, current_volume, face_flow,
            batch.local_mass_info["rainfall"], batch,
        )
        torch.testing.assert_close(signed, torch.tensor([2.0, -1.0, -1.0]))

        fine_loss = self.loss(
            predicted_volume, current_volume, face_flow,
            batch.local_mass_info["rainfall"], batch,
        )
        torch.testing.assert_close(fine_loss, signed.abs().sum())

        regional_signed = scatter(
            signed, batch.hierarchy_0_cluster, dim=0,
            dim_size=int(batch.hierarchy_0_num_nodes), reduce="sum",
        )
        torch.testing.assert_close(regional_signed, torch.tensor([1.0, -1.0]))
        self.assertLessEqual(regional_signed.abs().sum().item(), fine_loss.item())

        trainer = make_trainer(self.loss, [1.0, 1.0])
        combined_loss = PhysicsInformedTrainer._get_local_mass_loss(
            trainer, 0, predicted_volume, current_volume, face_flow,
            fine_loss, batch,
        )
        torch.testing.assert_close(trainer.latest_coarse_local_loss, torch.tensor(2.0))
        torch.testing.assert_close(combined_loss, torch.tensor(6.0))

        combined_loss.backward()
        self.assertIsNotNone(predicted_volume.grad)
        self.assertTrue(torch.isfinite(predicted_volume.grad).all())

    def test_boundary_node_is_excluded_but_its_edge_exchange_remains_on_real_node(self):
        edge_index = torch.tensor([[0], [1]], dtype=torch.long)
        boundary = torch.tensor([False, True])
        batch = make_batch(edge_index, 2, boundary=boundary)
        residual = self.loss.signed_node_residuals(
            torch.zeros((2, 1)), torch.zeros((2, 1)), torch.tensor([[3.0]]),
            batch.local_mass_info["rainfall"], batch,
        )
        # The real node's residual includes the exchange with the boundary;
        # the ghost/boundary node itself is excluded from local physics.
        torch.testing.assert_close(residual, torch.tensor([3.0, 0.0]))

    def test_zero_weight_intermediate_level_still_pools_to_enabled_coarser_level(self):
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        batch = make_batch(
            edge_index,
            3,
            clusters=[torch.tensor([0, 0, 1]), torch.tensor([0, 0])],
        )
        current_volume = torch.zeros((3, 1))
        predicted_volume = torch.tensor([[5.0], [0.0], [0.0]])
        face_flow = torch.zeros((2, 1))
        rainfall = batch.local_mass_info["rainfall"]

        trainer = make_trainer(self.loss, [1.0, 0.0, 1.0])
        combined_loss = PhysicsInformedTrainer._get_local_mass_loss(
            trainer, 0, predicted_volume, current_volume, face_flow,
            torch.tensor(0.0), batch,
        )
        # Fine loss is 5; the enabled second-level regional loss is also 5.
        torch.testing.assert_close(trainer.latest_coarse_local_loss, torch.tensor(5.0))
        torch.testing.assert_close(combined_loss, torch.tensor(10.0))

    def test_equal_direct_weights_apply_to_fine_and_each_coarse_resolution(self):
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        batch = make_batch(
            edge_index,
            3,
            clusters=[torch.tensor([0, 0, 1]), torch.tensor([0, 0])],
        )
        current_volume = torch.zeros((3, 1))
        predicted_volume = torch.tensor([[5.0], [0.0], [0.0]])
        face_flow = torch.zeros((2, 1))
        rainfall = batch.local_mass_info["rainfall"]

        trainer = make_trainer(self.loss, [1.0, 1.0, 1.0])
        combined_loss = PhysicsInformedTrainer._get_local_mass_loss(
            trainer, 0, predicted_volume, current_volume, face_flow,
            torch.tensor(0.0), batch,
        )

        # Fine, first coarse, and second coarse residual L1 are all 5.
        torch.testing.assert_close(combined_loss, torch.tensor(15.0))
        torch.testing.assert_close(
            trainer.latest_scaled_local_loss_components['resolution_0'], torch.tensor(5.0)
        )
        torch.testing.assert_close(
            trainer.latest_scaled_local_loss_components['resolution_1'], torch.tensor(5.0)
        )
        torch.testing.assert_close(
            trainer.latest_scaled_local_loss_components['resolution_2'], torch.tensor(5.0)
        )

    def test_zero_change_rainfall_and_flow_gives_zero_residual(self):
        edge_index = torch.tensor([[0], [1]], dtype=torch.long)
        batch = make_batch(edge_index, 2)
        residual = self.loss.signed_node_residuals(
            torch.zeros((2, 1)), torch.zeros((2, 1)), torch.zeros((1, 1)),
            batch.local_mass_info["rainfall"], batch,
        )
        torch.testing.assert_close(residual, torch.zeros(2))

    def test_flow_is_integrated_over_timestep_and_rainfall_is_subtracted(self):
        self.loss.delta_t = 2
        edge_index = torch.tensor([[0], [1]], dtype=torch.long)
        rainfall = torch.tensor([4.0, 5.0])
        batch = make_batch(edge_index, 2, rainfall=rainfall)
        residual = self.loss.signed_node_residuals(
            torch.zeros((2, 1)), torch.zeros((2, 1)), torch.tensor([[3.0]]),
            batch.local_mass_info["rainfall"], batch,
        )
        # Node 0 loses 3*2 flow units and receives 4 rainfall units;
        # node 1 receives that flow and loses 5 rainfall units.
        torch.testing.assert_close(residual, torch.tensor([2.0, -11.0]))

    def test_validation_stats_records_coarse_residual_per_level(self):
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        batch = make_batch(
            edge_index, 3, clusters=[torch.tensor([0, 0, 1])]
        )
        batch.global_mass_info = {
            "total_rainfall": torch.tensor([0.0]),
            "inflow_edges_mask": torch.zeros(2, dtype=torch.bool),
            "outflow_edges_mask": torch.zeros(2, dtype=torch.bool),
        }
        stats = ValidationStats(
            normalizer=object(), is_normalized=False, delta_t=1,
            physics_loss_config={
                'use_local_mass_loss': True,
                'local_mass_loss_scale': 1.0,
                'local_mass_loss_weight': 1.0,
                'local_mass_loss_weights_per_resolution': [1.0, 1.0],
            },
        )
        stats.update_physics_informed_stats_for_timestep(
            torch.zeros((3, 1)), torch.zeros((3, 1)),
            torch.tensor([[2.0], [1.0]]), batch,
        )
        self.assertEqual(stats.raw_local_residual_l1_by_resolution[0], [4.0])
        self.assertEqual(stats.raw_local_residual_l1_by_resolution[1], [2.0])
        self.assertEqual(stats.weighted_local_physics_loss_total_lists, [6.0])
        self.assertEqual(stats.weighted_local_physics_loss_by_resolution[0], [4.0])
        self.assertEqual(stats.weighted_local_physics_loss_by_resolution[1], [2.0])

    def test_validation_stats_matches_trainer_for_multiple_coarse_levels(self):
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        batch = make_batch(
            edge_index, 3,
            clusters=[torch.tensor([0, 0, 1]), torch.tensor([0, 1])],
        )
        batch.global_mass_info = {
            "total_rainfall": torch.tensor([0.0]),
            "inflow_edges_mask": torch.zeros(2, dtype=torch.bool),
            "outflow_edges_mask": torch.zeros(2, dtype=torch.bool),
        }
        current_volume = torch.zeros((3, 1))
        predicted_volume = torch.zeros((3, 1), requires_grad=True)
        face_flow = torch.tensor([[2.0], [1.0]])
        weights = [1.0, 1.0, 1.0]

        trainer = make_trainer(self.loss, weights)
        fine_loss = self.loss(
            predicted_volume, current_volume, face_flow,
            batch.local_mass_info["rainfall"], batch,
        )
        trainer_total = PhysicsInformedTrainer._get_local_mass_loss(
            trainer, 0, predicted_volume, current_volume, face_flow,
            fine_loss, batch,
        )

        stats = ValidationStats(
            normalizer=object(), is_normalized=False, delta_t=1,
            physics_loss_config={
                'use_local_mass_loss': True,
                'local_mass_loss_scale': 1.0,
                'local_mass_loss_weight': 1.0,
                'local_mass_loss_weights_per_resolution': weights,
            },
        )
        stats.update_physics_informed_stats_for_timestep(
            predicted_volume.detach(), current_volume, face_flow, batch,
        )

        self.assertEqual(stats.raw_local_residual_l1_by_resolution[0], [4.0])
        self.assertEqual(stats.raw_local_residual_l1_by_resolution[1], [2.0])
        self.assertEqual(stats.raw_local_residual_l1_by_resolution[2], [2.0])
        self.assertAlmostEqual(trainer_total.item(), 8.0)
        self.assertEqual(stats.weighted_local_physics_loss_total_lists, [8.0])
        for resolution, expected in enumerate((4.0, 2.0, 2.0)):
            self.assertEqual(stats.weighted_local_physics_loss_by_resolution[resolution], [expected])

    def test_recursive_pooling_rejects_wrong_level_mapping_size(self):
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        batch = make_batch(
            edge_index, 3,
            clusters=[torch.tensor([0, 0, 1]), torch.tensor([0, 1])],
        )
        batch.hierarchy_1_cluster = torch.tensor([0])
        residual = torch.tensor([2.0, -1.0, -1.0])

        with self.assertRaisesRegex(
            ValueError,
            'hierarchy level 1 cluster has 1 entries, but the current residual has 2 entries',
        ):
            self.loss.pool_signed_residuals_by_resolution(residual, batch)

    def test_model_forward_time_is_separate_from_full_evaluation_time(self):
        stats = ValidationStats()
        stats.add_model_forward_time(0.002)
        stats.add_model_forward_time(0.004)
        stats.val_start_time = 100.0
        stats.val_end_time = 106.0
        stats.pred_list.append(torch.zeros(1))
        self.assertAlmostEqual(stats.get_inference_time(), 0.003)
        self.assertAlmostEqual(stats.get_evaluation_time_per_timestep(), 6.0)


if __name__ == "__main__":
    unittest.main()
