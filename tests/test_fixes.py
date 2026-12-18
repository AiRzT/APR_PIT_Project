from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from apr_pit.config import load_config, smoke_test_config
from apr_pit.model import APRPiT, PhysicsGuidedSparseAttention
from apr_pit.sampling import APRController, CollocationPool, normalize_residual_scores
from apr_pit.trainer import APRPiTTrainer


def tiny_config(dimensions: int = 2) -> dict:
    config = smoke_test_config(load_config(PROJECT_ROOT / "configs" / f"tunnel_{dimensions}d.yaml"))
    config["model"].update(
        transformer_layers=2,
        d_model=16,
        attention_heads=4,
        correction_heads=1,
        ffn_width=32,
        mlp_layers=2,
        mlp_width=16,
        fourier_frequencies=4,
        modulation_layers=1,
        modulation_width=12,
        local_window=8,
        global_anchors=4,
        sparse_switch=16,
        context_points=32,
        neighbor_mode="auto",
    )
    return config


class NeighborIndicesTests(unittest.TestCase):
    def test_morton_3d_float32_preserves_z_axis(self) -> None:
        coords = torch.tensor(
            [
                [0.9, 0.9, 0.9, 0.10],
                [0.9, 0.9, 0.9, 0.101],
                [0.9, 0.9, 0.9, 0.50],
                [0.9, 0.9, 0.9, 0.90],
            ],
            dtype=torch.float32,
        )
        codes = PhysicsGuidedSparseAttention._morton_codes(coords)
        self.assertEqual(codes.dtype, torch.int64)
        self.assertEqual(torch.unique(codes).numel(), 4)
        self.assertTrue((codes >= 0).all())
        self.assertLess(int((codes[1] - codes[0]).abs()), int((codes[3] - codes[0]).abs()))

    def test_2d_and_3d_neighbors_preserve_spatial_locality_without_duplicates(self) -> None:
        torch.manual_seed(11)
        for dimensions in (2, 3):
            for mode in ("knn", "morton"):
                with self.subTest(dimensions=dimensions, mode=mode):
                    config = tiny_config(dimensions)
                    config["model"]["neighbor_mode"] = mode
                    config["model"]["local_window"] = 8
                    config["model"]["global_anchors"] = 0
                    attn = PhysicsGuidedSparseAttention(config["model"])
                    ctx = torch.rand(512, dimensions + 1, dtype=torch.float32)
                    query = torch.rand(32, dimensions + 1, dtype=torch.float32)
                    residual = torch.rand(512, dtype=torch.float32)
                    idx = attn._neighbor_indices(query, residual, ctx)
                    self.assertEqual(idx.shape, (32, 8))
                    for row in idx:
                        self.assertEqual(torch.unique(row).numel(), 8)
                    diff = (ctx[idx] - query[:, None, :]).abs()
                    axis_means = diff.mean(dim=(0, 1))
                    for axis in range(dimensions + 1):
                        self.assertLess(float(axis_means[axis]), 0.25)

    def test_3d_z_only_grid_neighbors_match_z_in_float32(self) -> None:
        z_values = torch.linspace(0.0, 1.0, 64, dtype=torch.float32)
        ctx = torch.stack(
            [
                torch.full_like(z_values, 0.875),
                torch.full_like(z_values, 0.625),
                torch.full_like(z_values, 0.375),
                z_values,
            ],
            dim=1,
        )
        query = torch.tensor([[0.875, 0.625, 0.375, 0.75]], dtype=torch.float32)
        residual = torch.zeros(64, dtype=torch.float32)
        for mode in ("knn", "morton"):
            with self.subTest(mode=mode):
                config = tiny_config(3)
                config["model"]["neighbor_mode"] = mode
                config["model"]["local_window"] = 6
                config["model"]["global_anchors"] = 0
                attn = PhysicsGuidedSparseAttention(config["model"])
                idx = attn._neighbor_indices(query, residual, ctx)[0]
                max_dz = float((ctx[idx, 3] - 0.75).abs().max())
                self.assertLess(max_dz, 0.06)


class UnifiedContextTests(unittest.TestCase):
    def test_single_point_and_chunked_inference_match_full_batch(self) -> None:
        torch.manual_seed(23)
        for dimensions in (2, 3):
            for sparse_switch in (16, 64):
                with self.subTest(dimensions=dimensions, sparse_switch=sparse_switch):
                    config = tiny_config(dimensions)
                    config["model"]["sparse_switch"] = sparse_switch
                    model = APRPiT(config).eval()
                    model.update_context_residuals(torch.linspace(0.01, 10.0, 32))
                    coords = torch.rand(17, dimensions + 1)
                    full = model(coords)
                    singles = [model(coords[i : i + 1]) for i in range(coords.shape[0])]
                    chunks = [model(coords[i : i + 5]) for i in range(0, coords.shape[0], 5)]
                    for name in (*model.field_names, "auxiliary_physics"):
                        single_cat = torch.cat([item[name] for item in singles], dim=0)
                        chunk_cat = torch.cat([item[name] for item in chunks], dim=0)
                        torch.testing.assert_close(single_cat, full[name], rtol=1e-5, atol=1e-5)
                        torch.testing.assert_close(chunk_cat, full[name], rtol=1e-5, atol=1e-5)

    def test_inference_uses_auxiliary_physics_instead_of_zeros(self) -> None:
        torch.manual_seed(31)
        config = tiny_config(2)
        model = APRPiT(config).eval()
        with torch.no_grad():
            model.auxiliary_decoder.bias.fill_(1.5)
        coords = torch.rand(6, 3)
        inferred = model(coords)
        explicit_aux = model(coords, physics_features=inferred["auxiliary_physics"])
        explicit_zero = model(coords, physics_features=torch.zeros(6, 3))
        for name in model.field_names:
            torch.testing.assert_close(inferred[name], explicit_aux[name], rtol=1e-6, atol=1e-6)
        max_diff = max(
            float((inferred[name] - explicit_zero[name]).abs().max().detach())
            for name in model.field_names
        )
        self.assertGreater(max_diff, 1e-4)

    def test_autograd_matches_finite_difference_with_auxiliary_physics(self) -> None:
        torch.manual_seed(37)
        config = tiny_config(2)
        config["model"]["sparse_switch"] = 64
        config["model"]["kappa_buoyancy"] = 0.0
        model = APRPiT(config).double().eval()
        base = torch.tensor([[0.45, 0.55, 0.35]], dtype=torch.float64, requires_grad=True)
        out = model(base)
        grad = torch.autograd.grad(out["normalized_output"][:, 3].sum(), base)[0][0]
        eps = 1.0e-5
        with torch.no_grad():
            for axis in range(3):
                step = torch.zeros_like(base)
                step[0, axis] = eps
                plus = model(base.detach() + step)["normalized_output"][0, 3].item()
                minus = model(base.detach() - step)["normalized_output"][0, 3].item()
                fd = (plus - minus) / (2.0 * eps)
                self.assertAlmostEqual(float(grad[axis].item()), fd, places=6)


class LBFGSAndConvergenceTests(unittest.TestCase):
    def test_lbfgs_chunked_gradient_accumulation_matches_single_pass(self) -> None:
        torch.manual_seed(43)
        config = tiny_config(2)
        config["sampling"].update(initial_interior=18, initial_boundary=12, initial_initial=10)
        config["training"].update(pde_batch=5, bc_batch=4, ic_batch=3)
        with tempfile.TemporaryDirectory() as tmp:
            trainer = APRPiTTrainer(config, torch.device("cpu"), tmp)
            stage_batch = trainer._draw_lbfgs_stage(0, 0, 0, full_batch=True)

            trainer.model.zero_grad(set_to_none=True)
            accum = trainer._accumulate_lbfgs_loss(stage_batch)
            accum_grads = [
                p.grad.detach().clone() for p in trainer.model.parameters() if p.grad is not None
            ]

            ref_config = copy.deepcopy(config)
            ref_config["training"].update(pde_batch=100, bc_batch=100, ic_batch=100)
            trainer.config = ref_config
            trainer.model.zero_grad(set_to_none=True)
            single = trainer._accumulate_lbfgs_loss(stage_batch)
            single_grads = [
                p.grad.detach().clone() for p in trainer.model.parameters() if p.grad is not None
            ]

            for key in ("total", "pde", "bc", "ic", "latent", "mean_residual"):
                torch.testing.assert_close(accum[key], single[key], rtol=1e-5, atol=1e-5)
            self.assertEqual(len(accum_grads), len(single_grads))
            for g_acc, g_ref in zip(accum_grads, single_grads, strict=True):
                torch.testing.assert_close(g_acc, g_ref, rtol=1e-4, atol=1e-4)

    def test_lbfgs_multi_round_resampling_covers_entire_pool(self) -> None:
        torch.manual_seed(53)
        config = tiny_config(2)
        config["sampling"].update(initial_interior=24, initial_boundary=12, initial_initial=8)
        config["training"].update(pde_batch=6, bc_batch=6, ic_batch=4)
        config["training"]["lbfgs"].update(
            iterations=4,
            inner_iterations=1,
            full_batch=False,
            pde_points=10,
            bc_points=12,
            ic_points=8,
            resample_interval=1,
            eval_interval=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            trainer = APRPiTTrainer(config, torch.device("cpu"), tmp)
            visited: set[int] = set()
            seen_batches: list[list[int]] = []
            for _ in range(3):
                stage = trainer._draw_lbfgs_stage(10, 12, 8, full_batch=False)
                ids = stage["pde_index"].tolist()
                self.assertEqual(len(ids), len(set(ids)))
                seen_batches.append(ids)
                visited.update(ids)
            self.assertEqual(len(visited), 24)
            self.assertNotEqual(seen_batches[0], seen_batches[1])

            trainer.train_lbfgs()
            self.assertTrue((Path(tmp) / "checkpoint_final.pt").is_file())
            records = [
                json.loads(line)
                for line in (Path(tmp) / "history.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            lbfgs_records = [r for r in records if r["stage"] == "lbfgs"]
            self.assertEqual(len(lbfgs_records), 4)
            self.assertEqual(lbfgs_records[0]["lbfgs_pde_points"], 10)

    def test_convergence_interval_reachable_and_checks_bc_ic_thresholds(self) -> None:
        torch.manual_seed(61)
        full_2d = load_config(PROJECT_ROOT / "configs" / "tunnel_2d.yaml")
        self.assertGreaterEqual(
            int(full_2d["training"]["adam_epochs"]) // int(full_2d["training"]["convergence_interval"]),
            int(full_2d["training"]["convergence_cycles"]) + 1,
        )

        config = tiny_config(2)
        config["sampling"].update(
            initial_interior=16,
            initial_boundary=12,
            initial_initial=8,
            evaluation_points=8,
            adapt_interval=100,
        )
        config["training"].update(
            adam_epochs=6,
            pde_batch=8,
            bc_batch=6,
            ic_batch=4,
            convergence_interval=1,
            convergence_loss=10.0,
            convergence_residual=1.0e6,
            convergence_bc=1.0e-12,
            convergence_ic=1.0e6,
            convergence_cycles=2,
        )
        with tempfile.TemporaryDirectory() as tmp:
            trainer = APRPiTTrainer(config, torch.device("cpu"), tmp)
            trainer.train_adam()
            self.assertEqual(trainer.adam_steps_completed, 6)

        config["training"]["convergence_bc"] = 1.0e6
        with tempfile.TemporaryDirectory() as tmp:
            trainer = APRPiTTrainer(config, torch.device("cpu"), tmp)
            trainer.train_adam()
            self.assertLess(trainer.adam_steps_completed, 6)
            self.assertEqual(trainer.adam_steps_completed, 3)


class APRQuantileNormalizationTests(unittest.TestCase):
    def test_quantile_normalization_prevents_outlier_collapse(self) -> None:
        config = tiny_config(2)
        config["sampling"].update(
            max_points=200,
            top_fraction=0.10,
            prune_threshold=0.05,
            normalization="quantile",
            normalization_quantile=0.95,
        )
        generator = torch.Generator().manual_seed(71)
        pool = CollocationPool.initialize(100, generator)
        scores = torch.linspace(0.2, 1.0, 100).reshape(-1, 1)
        scores[-1, 0] = 1000.0
        pool.residual_scores = scores.clone()

        quantile_controller = APRController(config)
        stats_q = quantile_controller.refine(pool, generator)
        self.assertEqual(stats_q["pruned"], 0)
        self.assertGreaterEqual(stats_q["points_after"], 100)
        self.assertLess(stats_q["normalization_scale"], 2.0)

        max_config = copy.deepcopy(config)
        max_config["sampling"]["normalization"] = "max"
        pool_max = CollocationPool.initialize(100, torch.Generator().manual_seed(71))
        pool_max.residual_scores = scores.clone()
        stats_max = APRController(max_config).refine(pool_max, torch.Generator().manual_seed(71))
        self.assertGreaterEqual(stats_max["pruned"], 85)

    def test_mean_mode_and_sparse_zero_fallback(self) -> None:
        scores = torch.zeros(100, 1)
        scores[-2:, 0] = torch.tensor([1.0, 2.0])
        norm_q, scale_q = normalize_residual_scores(scores, mode="quantile", quantile=0.95)
        self.assertGreater(float(scale_q), 0.0)
        self.assertTrue(torch.isfinite(norm_q).all())
        norm_m, scale_m = normalize_residual_scores(
            torch.tensor([1.0, 2.0, 3.0, 4.0]), mode="mean"
        )
        self.assertAlmostEqual(float(scale_m), 2.5, places=6)
        self.assertAlmostEqual(float(norm_m[0]), 0.4, places=6)


if __name__ == "__main__":
    unittest.main()
