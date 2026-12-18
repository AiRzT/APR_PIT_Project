from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import save_config
from .model import APRPiT
from .physics import TunnelFirePhysics
from .sampling import (
    APRController,
    CollocationPool,
    coordinate_dimensions,
    sample_boundary,
    sample_initial,
    sample_interior,
)
from .utils import append_jsonl, trainable_parameter_count


class APRPiTTrainer:
    def __init__(self, config: dict[str, Any], device: torch.device, output_dir: str | Path) -> None:
        self.config = config
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        save_config(config, self.output_dir / "resolved_config.yaml")

        self.generator = torch.Generator(device="cpu").manual_seed(int(config["seed"]))
        self.model = APRPiT(config).to(device)
        self.physics = TunnelFirePhysics(config)
        self.apr = APRController(config)
        sampling = config["sampling"]
        dimensions = coordinate_dimensions(config)
        self.pool = CollocationPool.initialize(
            int(sampling["initial_interior"]), self.generator, dimensions
        )
        self.boundary_points, self.boundary_types = sample_boundary(
            int(sampling["initial_boundary"]), self.generator, dimensions
        )
        boundary_order = torch.randperm(self.boundary_points.shape[0], generator=self.generator)
        self.boundary_points = self.boundary_points[boundary_order]
        self.boundary_types = self.boundary_types[boundary_order]
        self.initial_points = sample_initial(
            int(sampling["initial_initial"]), self.generator, dimensions
        )
        self.evaluation_points = sample_interior(
            int(sampling["evaluation_points"]), self.generator, dimensions
        )

        training = config["training"]
        betas = tuple(float(value) for value in training["adam_betas"])
        self.adam = torch.optim.Adam(
            self.model.parameters(),
            lr=float(training["learning_rate"]),
            betas=betas,
            eps=float(training["adam_epsilon"]),
        )
        interval = int(training["lr_decay_interval"])
        decay = float(training["lr_decay"])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.adam, lr_lambda=lambda step: decay ** (step // max(interval, 1))
        )
        self.history_path = self.output_dir / "history.jsonl"
        self.start_time = time.perf_counter()
        self.previous_fixed_loss: float | None = None
        self.convergence_streak = 0
        self.adam_steps_completed = 0
        self._lbfgs_samplers: dict[str, tuple[torch.Tensor, int]] = {}

    def _random_subset(
        self,
        points: torch.Tensor,
        batch_size: int,
        tags: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size = min(batch_size, points.shape[0])
        index = torch.randint(points.shape[0], (batch_size,), generator=self.generator)
        selected_tags = tags[index] if tags is not None else None
        return points[index], selected_tags

    def _draw_batches(self) -> dict[str, torch.Tensor]:
        training = self.config["training"]
        sampling = self.config["sampling"]
        index, pde_points, residual_hint, physics_features = self.pool.sample(
            int(training["pde_batch"]),
            self.generator,
            normalization=str(sampling.get("normalization", "quantile")),
            quantile=float(sampling.get("normalization_quantile", 0.95)),
            epsilon=float(self.config["physics"]["epsilon"]),
        )
        bc_points, bc_types = self._random_subset(
            self.boundary_points, int(training["bc_batch"]), self.boundary_types
        )
        ic_points, _ = self._random_subset(self.initial_points, int(training["ic_batch"]), None)
        assert bc_types is not None
        return {
            "pool_index": index,
            "pde_points": pde_points,
            "residual_hint": residual_hint,
            "physics_features": physics_features,
            "bc_points": bc_points,
            "bc_types": bc_types,
            "ic_points": ic_points,
        }

    def _losses(self, batch: dict[str, torch.Tensor], update_pool: bool) -> dict[str, torch.Tensor]:
        pde_coordinates = batch["pde_points"].to(self.device).requires_grad_(True)
        if self.model.uses_fixed_context:
            pde_prediction = self.model(pde_coordinates)
        else:
            residual_hint = batch["residual_hint"].to(self.device)
            cached_features = batch["physics_features"].to(self.device)
            pde_prediction = self.model(pde_coordinates, residual_hint, cached_features)
        residual = self.physics.residuals(pde_prediction, pde_coordinates)
        pde_loss = self.physics.pde_loss(residual)
        latent_loss = torch.mean(
            (pde_prediction["auxiliary_physics"] - residual["physics_features"].detach()).square()
        )

        if update_pool:
            index = batch["pool_index"]
            self.pool.residual_scores[index] = residual["scalar"].detach().cpu()
            self.pool.physics_features[index] = residual["physics_features"].detach().cpu()

        bc_coordinates = batch["bc_points"].to(self.device).requires_grad_(True)
        bc_prediction = self.model(bc_coordinates)
        bc_loss = self.physics.boundary_loss(
            bc_prediction, bc_coordinates, batch["bc_types"].to(self.device)
        )

        ic_coordinates = batch["ic_points"].to(self.device).requires_grad_(True)
        ic_prediction = self.model(ic_coordinates)
        ic_loss = self.physics.initial_loss(ic_prediction)

        training = self.config["training"]
        total = (
            float(training["lambda_pde"]) * pde_loss
            + float(training["lambda_bc"]) * bc_loss
            + float(training["lambda_ic"]) * ic_loss
            + float(training["lambda_latent"]) * latent_loss
        )
        return {
            "total": total,
            "pde": pde_loss,
            "bc": bc_loss,
            "ic": ic_loss,
            "latent": latent_loss,
            "mean_residual": residual["scalar"].mean(),
        }

    def _log(self, stage: str, step: int, losses: dict[str, torch.Tensor], **extra: Any) -> None:
        record: dict[str, Any] = {
            "stage": stage,
            "step": int(step),
            "elapsed_seconds": time.perf_counter() - self.start_time,
            "pool_size": len(self.pool),
        }
        for name, value in losses.items():
            record[name] = float(value.detach().cpu())
        record.update(extra)
        append_jsonl(self.history_path, record)
        print(
            f"[{stage} {step:>6}] total={record.get('total', float('nan')):.4e} "
            f"pde={record.get('pde', float('nan')):.4e} pool={len(self.pool)}"
        )

    def score_points(self, points: torch.Tensor, chunk_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        if chunk_size is None:
            chunk_size = min(int(self.config["training"]["pde_batch"]), 4096)
        scores: list[torch.Tensor] = []
        features: list[torch.Tensor] = []
        for start in range(0, points.shape[0], chunk_size):
            chunk = points[start : start + chunk_size].to(self.device).requires_grad_(True)
            prediction = self.model(chunk)
            residual = self.physics.residuals(prediction, chunk)
            scores.append(residual["scalar"].detach().cpu())
            features.append(residual["physics_features"].detach().cpu())
            del prediction, residual, chunk
        self.model.train()
        return torch.cat(scores), torch.cat(features)

    def _refresh_context_residuals(self) -> float | None:
        if not self.model.uses_fixed_context:
            return None
        scores, _ = self.score_points(self.model.context_coordinates.detach().cpu())
        sampling = self.config["sampling"]
        scale = self.model.update_context_residuals(
            scores,
            mode=str(sampling.get("normalization", "quantile")),
            quantile=float(sampling.get("normalization_quantile", 0.95)),
            epsilon=float(self.config["physics"]["epsilon"]),
        )
        return float(scale)

    def adapt(self, epoch: int) -> dict[str, int | float]:
        scores, features = self.score_points(self.pool.points)
        self.pool.replace_scores(scores, features)
        statistics = self.apr.refine(self.pool, self.generator)
        context_scale = self._refresh_context_residuals()
        if context_scale is not None:
            statistics["context_normalization_scale"] = context_scale
        append_jsonl(
            self.history_path,
            {"stage": "apr", "step": epoch, **statistics, "elapsed_seconds": time.perf_counter() - self.start_time},
        )
        print(
            f"[apr {epoch:>7}] {statistics['points_before']} -> {statistics['points_after']} "
            f"(pruned={statistics['pruned']}, added={statistics['added']})"
        )
        return statistics

    def _resolve_convergence_interval(self) -> int:
        training = self.config["training"]
        configured = int(training.get("convergence_interval", 0))
        if configured > 0:
            return configured
        epochs = int(training["adam_epochs"])
        cycles = max(1, int(training["convergence_cycles"]))
        adapt_interval = int(self.config["sampling"]["adapt_interval"])
        if adapt_interval > 0 and epochs // adapt_interval >= cycles + 1:
            return adapt_interval
        if epochs <= 0:
            return 0
        return max(1, epochs // (cycles + 1))

    def evaluate_convergence(self, epoch: int, stage: str = "adam") -> bool:
        self.model.eval()
        chunk_size = min(int(self.config["training"]["pde_batch"]), 4096)
        pde_sum = 0.0
        latent_sum = 0.0
        residual_sum = 0.0
        interior_count = 0
        for start in range(0, self.evaluation_points.shape[0], chunk_size):
            coordinates = self.evaluation_points[start : start + chunk_size].to(
                self.device
            ).requires_grad_(True)
            prediction = self.model(coordinates)
            residual = self.physics.residuals(prediction, coordinates)
            count = coordinates.shape[0]
            pde_sum += float(residual["vector"].square().mean().detach().cpu()) * count
            latent_sum += float(
                (prediction["auxiliary_physics"] - residual["physics_features"].detach())
                .square()
                .mean()
                .detach()
                .cpu()
            ) * count
            residual_sum += float(residual["scalar"].mean().detach().cpu()) * count
            interior_count += count
            del coordinates, prediction, residual

        inlet_sum = 0.0
        inlet_count = 0
        outlet_sum = 0.0
        outlet_count = 0
        wall_sum = 0.0
        wall_count = 0
        for start in range(0, self.boundary_points.shape[0], chunk_size):
            coordinates = self.boundary_points[start : start + chunk_size].to(
                self.device
            ).requires_grad_(True)
            tags = self.boundary_types[start : start + chunk_size].to(self.device)
            prediction = self.model(coordinates)
            terms = self.physics.boundary_loss_terms(prediction, coordinates, tags)
            inlet_sum += float(terms["inlet_sum"].detach().cpu())
            inlet_count += int(terms["inlet_count"])
            outlet_sum += float(terms["outlet_sum"].detach().cpu())
            outlet_count += int(terms["outlet_count"])
            wall_sum += float(terms["wall_sum"].detach().cpu())
            wall_count += int(terms["wall_count"])
            del coordinates, tags, prediction, terms

        ic_sum = 0.0
        for start in range(0, self.initial_points.shape[0], chunk_size):
            coordinates = self.initial_points[start : start + chunk_size].to(self.device)
            prediction = self.model(coordinates)
            count = coordinates.shape[0]
            ic_sum += float(self.physics.initial_loss(prediction).detach().cpu()) * count
            del coordinates, prediction

        pde = pde_sum / max(interior_count, 1)
        latent = latent_sum / max(interior_count, 1)
        bc = (
            inlet_sum / max(inlet_count, 1)
            + outlet_sum / max(outlet_count, 1)
            + wall_sum / max(wall_count, 1)
        )
        ic = ic_sum / max(self.initial_points.shape[0], 1)
        bc_rms = math.sqrt(max(bc, 0.0))
        ic_rms = math.sqrt(max(ic, 0.0))
        training = self.config["training"]
        fixed_loss = (
            float(training["lambda_pde"]) * pde
            + float(training["lambda_bc"]) * bc
            + float(training["lambda_ic"]) * ic
            + float(training["lambda_latent"]) * latent
        )
        mean_residual = residual_sum / max(interior_count, 1)
        if self.previous_fixed_loss is None:
            relative_change: float | None = None
        else:
            relative_change = abs(fixed_loss - self.previous_fixed_loss) / (
                abs(self.previous_fixed_loss) + float(self.config["physics"]["epsilon"])
            )
        self.previous_fixed_loss = fixed_loss

        res_tol = float(training["convergence_residual"])
        bc_tol = float(training.get("convergence_bc", res_tol))
        ic_tol = float(training.get("convergence_ic", res_tol))
        passed = (
            relative_change is not None
            and relative_change < float(training["convergence_loss"])
            and mean_residual < res_tol
            and bc_rms < bc_tol
            and ic_rms < ic_tol
        )
        self.convergence_streak = self.convergence_streak + 1 if passed else 0
        required = int(training["convergence_cycles"])
        append_jsonl(
            self.history_path,
            {
                "stage": "convergence",
                "eval_stage": stage,
                "step": epoch,
                "fixed_loss": fixed_loss,
                "fixed_pde": pde,
                "fixed_bc": bc,
                "fixed_ic": ic,
                "fixed_latent": latent,
                "fixed_bc_rms": bc_rms,
                "fixed_ic_rms": ic_rms,
                "relative_loss_change": relative_change,
                "fixed_mean_residual": mean_residual,
                "convergence_streak": self.convergence_streak,
                "required_streak": required,
                "elapsed_seconds": time.perf_counter() - self.start_time,
            },
        )
        print(
            f"[eval {epoch:>6}] fixed_loss={fixed_loss:.4e} "
            f"residual={mean_residual:.4e} bc_rms={bc_rms:.4e} ic_rms={ic_rms:.4e} "
            f"streak={self.convergence_streak}/{required}"
        )
        self.model.train()
        return self.convergence_streak >= required

    def save_checkpoint(self, name: str, step: int) -> Path:
        path = self.output_dir / name
        torch.save(
            {
                "step": step,
                "config": self.config,
                "model": self.model.state_dict(),
                "adam": self.adam.state_dict(),
                "pool": {
                    "points": self.pool.points,
                    "residual_scores": self.pool.residual_scores,
                    "physics_features": self.pool.physics_features,
                },
            },
            path,
        )
        return path

    def train_adam(self) -> None:
        training = self.config["training"]
        epochs = int(training["adam_epochs"])
        log_interval = int(training["log_interval"])
        checkpoint_interval = int(training["checkpoint_interval"])
        adapt_interval = int(self.config["sampling"]["adapt_interval"])
        convergence_interval = self._resolve_convergence_interval()
        self.model.train()
        converged = False
        completed = 0
        for epoch in range(1, epochs + 1):
            batch = self._draw_batches()
            self.adam.zero_grad(set_to_none=True)
            losses = self._losses(batch, update_pool=True)
            losses["total"].backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), float(training["gradient_clip"]))
            self.adam.step()
            self.scheduler.step()
            completed = epoch

            if epoch == 1 or epoch % log_interval == 0 or epoch == epochs:
                self._log(
                    "adam",
                    epoch,
                    losses,
                    learning_rate=self.adam.param_groups[0]["lr"],
                )
            if convergence_interval > 0 and epoch % convergence_interval == 0:
                converged = self.evaluate_convergence(epoch, stage="adam")
            if not converged and adapt_interval > 0 and epoch % adapt_interval == 0:
                self.adapt(epoch)
            if checkpoint_interval > 0 and epoch % checkpoint_interval == 0:
                self.save_checkpoint(f"checkpoint_adam_{epoch:06d}.pt", epoch)
            if converged:
                print(f"Fixed-set convergence criteria reached at Adam epoch {epoch}.")
                break
        self.adam_steps_completed = completed
        self.save_checkpoint("checkpoint_adam_final.pt", completed)

    def _next_indices_without_replacement(self, key: str, total_size: int, count: int) -> torch.Tensor:
        if count <= 0 or count >= total_size:
            return torch.arange(total_size, dtype=torch.long)
        cached = self._lbfgs_samplers.get(key)
        if cached is None:
            perm = torch.randperm(total_size, generator=self.generator)
            cursor = 0
        else:
            perm, cursor = cached
            if perm.numel() == 0 or cursor >= perm.numel() or int(perm.max().item()) >= total_size:
                perm = torch.randperm(total_size, generator=self.generator)
                cursor = 0
        first = perm[cursor : cursor + count]
        cursor += first.shape[0]
        if first.shape[0] == count:
            self._lbfgs_samplers[key] = (perm, cursor)
            return first
        needed = count - first.shape[0]
        mask = torch.ones(total_size, dtype=torch.bool)
        mask[first] = False
        fresh = torch.randperm(total_size, generator=self.generator)
        remaining = fresh[mask[fresh]]
        extra = remaining[:needed]
        self._lbfgs_samplers[key] = (remaining, needed)
        return torch.cat((first, extra), dim=0)

    def _draw_lbfgs_stage(
        self,
        pde_points_target: int,
        bc_points_target: int,
        ic_points_target: int,
        full_batch: bool,
    ) -> dict[str, torch.Tensor]:
        if full_batch:
            pde_index = torch.arange(len(self.pool), dtype=torch.long)
            bc_index = torch.arange(self.boundary_points.shape[0], dtype=torch.long)
            ic_index = torch.arange(self.initial_points.shape[0], dtype=torch.long)
        else:
            pde_index = self._next_indices_without_replacement("pde", len(self.pool), pde_points_target)
            bc_index = self._next_indices_without_replacement(
                "bc", self.boundary_points.shape[0], bc_points_target
            )
            ic_index = self._next_indices_without_replacement(
                "ic", self.initial_points.shape[0], ic_points_target
            )
        return {
            "pde_index": pde_index,
            "pde_points": self.pool.points[pde_index],
            "bc_points": self.boundary_points[bc_index],
            "bc_types": self.boundary_types[bc_index],
            "ic_points": self.initial_points[ic_index],
        }

    def _accumulate_lbfgs_loss(self, stage_batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        training = self.config["training"]
        lambda_pde = float(training["lambda_pde"])
        lambda_bc = float(training["lambda_bc"])
        lambda_ic = float(training["lambda_ic"])
        lambda_latent = float(training["lambda_latent"])

        pde_points = stage_batch["pde_points"]
        bc_points = stage_batch["bc_points"]
        bc_types = stage_batch["bc_types"]
        ic_points = stage_batch["ic_points"]

        pde_chunk = max(1, int(training["pde_batch"]))
        bc_chunk = max(1, int(training["bc_batch"]))
        ic_chunk = max(1, int(training["ic_batch"]))

        n_pde = pde_points.shape[0]
        pde_sum = 0.0
        latent_sum = 0.0
        residual_sum = 0.0
        for start in range(0, n_pde, pde_chunk):
            coords = pde_points[start : start + pde_chunk].to(self.device).requires_grad_(True)
            count = coords.shape[0]
            weight = count / float(max(n_pde, 1))
            prediction = self.model(coords)
            residual = self.physics.residuals(prediction, coords)
            chunk_pde = self.physics.pde_loss(residual)
            chunk_latent = torch.mean(
                (prediction["auxiliary_physics"] - residual["physics_features"].detach()).square()
            )
            objective = weight * (lambda_pde * chunk_pde + lambda_latent * chunk_latent)
            objective.backward()
            pde_sum += float(chunk_pde.detach().cpu()) * count
            latent_sum += float(chunk_latent.detach().cpu()) * count
            residual_sum += float(residual["scalar"].mean().detach().cpu()) * count
            del coords, prediction, residual, chunk_pde, chunk_latent, objective

        if self.physics.inlet_mode == "open":
            total_inlet = 0
            total_outlet = int(((bc_types == 0) | (bc_types == 1)).sum().item())
        else:
            total_inlet = int((bc_types == 0).sum().item())
            total_outlet = int((bc_types == 1).sum().item())
        total_wall = int((bc_types >= 2).sum().item())
        inlet_denom = max(total_inlet, 1)
        outlet_denom = max(total_outlet, 1)
        wall_denom = max(total_wall, 1)

        inlet_sum = 0.0
        outlet_sum = 0.0
        wall_sum = 0.0
        for start in range(0, bc_points.shape[0], bc_chunk):
            coords = bc_points[start : start + bc_chunk].to(self.device).requires_grad_(True)
            tags = bc_types[start : start + bc_chunk].to(self.device)
            prediction = self.model(coords)
            terms = self.physics.boundary_loss_terms(prediction, coords, tags)
            chunk_bc = (
                terms["inlet_sum"] / inlet_denom
                + terms["outlet_sum"] / outlet_denom
                + terms["wall_sum"] / wall_denom
            )
            (lambda_bc * chunk_bc).backward()
            inlet_sum += float(terms["inlet_sum"].detach().cpu())
            outlet_sum += float(terms["outlet_sum"].detach().cpu())
            wall_sum += float(terms["wall_sum"].detach().cpu())
            del coords, tags, prediction, terms, chunk_bc

        n_ic = ic_points.shape[0]
        ic_sum = 0.0
        for start in range(0, n_ic, ic_chunk):
            coords = ic_points[start : start + ic_chunk].to(self.device)
            count = coords.shape[0]
            weight = count / float(max(n_ic, 1))
            prediction = self.model(coords)
            chunk_ic = self.physics.initial_loss(prediction)
            (weight * lambda_ic * chunk_ic).backward()
            ic_sum += float(chunk_ic.detach().cpu()) * count
            del coords, prediction, chunk_ic

        pde_value = pde_sum / max(n_pde, 1)
        latent_value = latent_sum / max(n_pde, 1)
        residual_value = residual_sum / max(n_pde, 1)
        bc_value = inlet_sum / inlet_denom + outlet_sum / outlet_denom + wall_sum / wall_denom
        ic_value = ic_sum / max(n_ic, 1)
        total_value = (
            lambda_pde * pde_value
            + lambda_bc * bc_value
            + lambda_ic * ic_value
            + lambda_latent * latent_value
        )
        return {
            "total": torch.tensor(total_value, device=self.device, dtype=torch.float32),
            "pde": torch.tensor(pde_value, device=self.device, dtype=torch.float32),
            "bc": torch.tensor(bc_value, device=self.device, dtype=torch.float32),
            "ic": torch.tensor(ic_value, device=self.device, dtype=torch.float32),
            "latent": torch.tensor(latent_value, device=self.device, dtype=torch.float32),
            "mean_residual": torch.tensor(residual_value, device=self.device, dtype=torch.float32),
        }

    def _make_lbfgs(self, config: dict[str, Any], max_iter: int) -> torch.optim.LBFGS:
        return torch.optim.LBFGS(
            self.model.parameters(),
            lr=1.0,
            max_iter=max_iter,
            history_size=int(config["history_size"]),
            tolerance_grad=float(config["tolerance_grad"]),
            tolerance_change=float(config["tolerance_change"]),
            line_search_fn="strong_wolfe",
        )

    def train_lbfgs(self) -> None:
        config = self.config["training"]["lbfgs"]
        iterations = int(config["iterations"])
        if iterations <= 0:
            self.save_checkpoint("checkpoint_final.pt", self.adam_steps_completed)
            return
        self._refresh_context_residuals()
        self.model.train()
        self._lbfgs_samplers.clear()
        self.convergence_streak = 0

        inner = max(1, int(config.get("inner_iterations", 20)))
        outer_steps = int(math.ceil(iterations / inner))
        full_batch = bool(config.get("full_batch", False))
        pde_points_target = int(config.get("pde_points", 0))
        bc_points_target = int(config.get("bc_points", 0))
        ic_points_target = int(config.get("ic_points", 0))
        resample_interval = max(1, int(config.get("resample_interval", 1)))
        eval_interval = int(config.get("eval_interval", 5))

        uses_full_dataset = full_batch or (
            (pde_points_target <= 0 or pde_points_target >= len(self.pool))
            and (bc_points_target <= 0 or bc_points_target >= self.boundary_points.shape[0])
            and (ic_points_target <= 0 or ic_points_target >= self.initial_points.shape[0])
        )

        optimizer: torch.optim.LBFGS | None = None
        stage_batch: dict[str, torch.Tensor] = {}
        latest: dict[str, torch.Tensor] = {}
        completed = 0

        for outer in range(1, outer_steps + 1):
            step_inner = min(inner, iterations - completed)
            if outer == 1 or (not uses_full_dataset and (outer - 1) % resample_interval == 0):
                stage_batch = self._draw_lbfgs_stage(
                    pde_points_target,
                    bc_points_target,
                    ic_points_target,
                    uses_full_dataset,
                )
                optimizer = self._make_lbfgs(config, step_inner)
            else:
                assert optimizer is not None
                optimizer.param_groups[0]["max_iter"] = step_inner

            assert optimizer is not None

            def closure() -> torch.Tensor:
                nonlocal latest
                optimizer.zero_grad(set_to_none=True)
                latest = self._accumulate_lbfgs_loss(stage_batch)
                return latest["total"]

            optimizer.step(closure)
            completed += step_inner
            self._log(
                "lbfgs",
                completed,
                latest,
                lbfgs_pde_points=int(stage_batch["pde_points"].shape[0]),
                lbfgs_bc_points=int(stage_batch["bc_points"].shape[0]),
                lbfgs_ic_points=int(stage_batch["ic_points"].shape[0]),
            )
            if eval_interval > 0 and outer % eval_interval == 0:
                if self.evaluate_convergence(self.adam_steps_completed + completed, stage="lbfgs"):
                    print(f"Fixed-set convergence criteria reached at L-BFGS iteration {completed}.")
                    break
        self.save_checkpoint("checkpoint_final.pt", self.adam_steps_completed + completed)

    def train(self) -> Path:
        print(f"Device: {self.device}")
        print(f"Trainable parameters: {trainable_parameter_count(self.model):,}")
        self.train_adam()
        self.train_lbfgs()
        return self.output_dir / "checkpoint_final.pt"
