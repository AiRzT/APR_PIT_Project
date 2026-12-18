from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .config import resolve_inlet_velocity, spatial_dimensions
from .sampling import latin_hypercube, normalize_residual_scores


class FourierEncoding(nn.Module):
    def __init__(self, input_dim: int, frequencies: int, sigma: float, seed: int) -> None:
        super().__init__()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        projection = torch.randn(frequencies, input_dim, generator=generator) * sigma
        self.register_buffer("projection", projection)

    @property
    def output_dim(self) -> int:
        return 2 * self.projection.shape[0]

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        phase = 2.0 * math.pi * coordinates @ self.projection.T
        return torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)


def _mlp(input_dim: int, hidden_dim: int, hidden_layers: int, output_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = input_dim
    for _ in range(hidden_layers):
        layers.extend((nn.Linear(current, hidden_dim), nn.Tanh()))
        current = hidden_dim
    layers.append(nn.Linear(current, output_dim))
    return nn.Sequential(*layers)


class PhysicsGuidedSparseAttention(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.d_model = int(config["d_model"])
        self.heads = int(config["attention_heads"])
        self.correction_heads = int(config["correction_heads"])
        self.head_dim = self.d_model // self.heads
        self.local_window = int(config["local_window"])
        self.global_anchors = int(config["global_anchors"])
        self.sparse_switch = int(config["sparse_switch"])
        self.kappa_residual = float(config["kappa_residual"])
        self.kappa_buoyancy = float(config["kappa_buoyancy"])
        self.diagonal_ad_context = bool(config.get("diagonal_ad_context", True))
        self.neighbor_mode = str(config.get("neighbor_mode", "auto"))
        self.knn_max_context = int(config.get("knn_max_context", 4096))
        self.knn_query_chunk = int(config.get("knn_query_chunk", 1024))
        self.morton_candidate_factor = int(config.get("morton_candidate_factor", 4))

        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(float(config.get("dropout", 0.0)))

    def _reshape(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(tensor.shape[0], self.heads, self.head_dim)

    @staticmethod
    def _morton_codes(coordinates: torch.Tensor) -> torch.Tensor:
        dimensions = coordinates.shape[1]
        bits = min(20, max(1, 62 // dimensions))
        max_grid = (1 << bits) - 1
        quantized = torch.round(
            coordinates.detach().to(torch.float32).clamp(0.0, 1.0) * float(max_grid)
        ).to(torch.int64)
        codes = torch.zeros(coordinates.shape[0], dtype=torch.int64, device=coordinates.device)
        for bit in range(bits):
            for dim in range(dimensions):
                shift = bit * dimensions + (dimensions - 1 - dim)
                codes = codes | (((quantized[:, dim] >> bit) & 1) << shift)
        return codes

    def _knn_neighbor_indices(
        self,
        query_coordinates: torch.Tensor,
        context_coordinates: torch.Tensor,
        window: int,
    ) -> torch.Tensor:
        n = query_coordinates.shape[0]
        m = context_coordinates.shape[0]
        if window >= m:
            return torch.arange(m, device=query_coordinates.device).unsqueeze(0).expand(n, -1)
        chunk = max(1, self.knn_query_chunk)
        parts: list[torch.Tensor] = []
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            distances = torch.cdist(query_coordinates[start:stop], context_coordinates)
            parts.append(torch.topk(distances, k=window, dim=1, largest=False).indices)
        return torch.cat(parts, dim=0)

    def _morton_neighbor_indices(
        self,
        query_coordinates: torch.Tensor,
        context_coordinates: torch.Tensor,
        window: int,
    ) -> torch.Tensor:
        n = query_coordinates.shape[0]
        m = context_coordinates.shape[0]
        if window >= m:
            return torch.arange(m, device=query_coordinates.device).unsqueeze(0).expand(n, -1)
        context_codes = self._morton_codes(context_coordinates)
        order = torch.argsort(context_codes)
        sorted_codes = context_codes[order]
        query_codes = self._morton_codes(query_coordinates)
        rank = torch.searchsorted(sorted_codes, query_codes).clamp(0, m - 1)
        candidate_window = min(m, max(window, window * max(1, self.morton_candidate_factor)))
        starts = (rank - candidate_window // 2).clamp(0, m - candidate_window)
        offsets = torch.arange(candidate_window, device=query_coordinates.device)
        candidates = order[starts[:, None] + offsets[None, :]]
        if candidate_window == window:
            return candidates
        candidate_coords = context_coordinates[candidates]
        sq_dist = torch.sum((candidate_coords - query_coordinates[:, None, :]).square(), dim=-1)
        nearest_local = torch.topk(sq_dist, k=window, dim=1, largest=False).indices
        return torch.gather(candidates, 1, nearest_local)

    def _neighbor_indices(
        self,
        coordinates: torch.Tensor,
        residual: torch.Tensor,
        context_coordinates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ctx_coords = coordinates if context_coordinates is None else context_coordinates
        n = coordinates.shape[0]
        m = ctx_coords.shape[0]
        window = min(self.local_window, m)
        if self.neighbor_mode == "knn":
            local = self._knn_neighbor_indices(coordinates, ctx_coords, window)
        elif self.neighbor_mode == "morton":
            local = self._morton_neighbor_indices(coordinates, ctx_coords, window)
        elif self.neighbor_mode == "auto":
            if m <= self.knn_max_context:
                local = self._knn_neighbor_indices(coordinates, ctx_coords, window)
            else:
                local = self._morton_neighbor_indices(coordinates, ctx_coords, window)
        else:
            raise ValueError(f"Unsupported neighbor_mode: {self.neighbor_mode!r}")

        anchors = min(self.global_anchors, m)
        if anchors == 0:
            return local
        global_index = torch.topk(residual, k=anchors, largest=True, sorted=False).indices
        global_index = global_index[None, :].expand(n, -1)
        return torch.cat((local, global_index), dim=1)

    def _physics_bias_dense(
        self,
        query_coordinates: torch.Tensor,
        query_residual: torch.Tensor,
        context_coordinates: torch.Tensor,
        context_residual: torch.Tensor,
    ) -> torch.Tensor:
        residual_bias = self.kappa_residual * query_residual[:, None] * context_residual[None, :]
        query_spatial = query_coordinates[:, 1:]
        context_spatial = context_coordinates[:, 1:]
        delta = context_spatial[None, :, :] - query_spatial[:, None, :]
        norm = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1.0e-8)
        vertical_alignment = torch.abs(delta[..., -1]) / norm
        return residual_bias + self.kappa_buoyancy * vertical_alignment

    def _physics_bias_sparse(
        self,
        query_coordinates: torch.Tensor,
        query_residual: torch.Tensor,
        context_coordinates: torch.Tensor,
        context_residual: torch.Tensor,
        neighbors: torch.Tensor,
    ) -> torch.Tensor:
        neighbor_residual = context_residual[neighbors]
        residual_bias = self.kappa_residual * query_residual[:, None] * neighbor_residual
        query_spatial = query_coordinates[:, 1:]
        context_spatial = context_coordinates[:, 1:]
        delta = context_spatial[neighbors] - query_spatial[:, None, :]
        norm = torch.linalg.vector_norm(delta, dim=-1).clamp_min(1.0e-8)
        vertical_alignment = torch.abs(delta[..., -1]) / norm
        return residual_bias + self.kappa_buoyancy * vertical_alignment

    def attend(
        self,
        tokens: torch.Tensor,
        coordinates: torch.Tensor,
        residual_hint: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        context_coordinates: torch.Tensor | None = None,
        context_residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = tokens.shape[0]
        query_residual = residual_hint.reshape(-1).detach().clamp(0.0, 1.0)
        detached_query_coords = coordinates.detach()
        if context_tokens is None:
            kv_tokens = tokens.detach() if self.diagonal_ad_context else tokens
            detached_ctx_coords = detached_query_coords
            ctx_residual = query_residual
        else:
            kv_tokens = context_tokens
            detached_ctx_coords = (
                detached_query_coords
                if context_coordinates is None
                else context_coordinates.detach()
            )
            ctx_residual = (
                query_residual
                if context_residual is None
                else context_residual.reshape(-1).detach().clamp(0.0, 1.0)
            )
        m = kv_tokens.shape[0]
        q = self._reshape(self.q_proj(tokens))
        k = self._reshape(self.k_proj(kv_tokens))
        v = self._reshape(self.v_proj(kv_tokens))

        if m <= self.sparse_switch:
            logits = torch.einsum("nhd,mhd->hnm", q, k) / math.sqrt(self.head_dim)
            logits = logits + self._physics_bias_dense(
                detached_query_coords,
                query_residual,
                detached_ctx_coords,
                ctx_residual,
            ).unsqueeze(0)
            weights = self.dropout(torch.softmax(logits, dim=-1))
            attended = torch.einsum("hnm,mhd->nhd", weights, v)
        else:
            neighbors = self._neighbor_indices(
                detached_query_coords,
                ctx_residual,
                detached_ctx_coords,
            )
            neighbor_k = k[neighbors]
            neighbor_v = v[neighbors]
            logits = torch.einsum("nhd,nkhd->nhk", q, neighbor_k) / math.sqrt(self.head_dim)
            logits = logits + self._physics_bias_sparse(
                detached_query_coords,
                query_residual,
                detached_ctx_coords,
                ctx_residual,
                neighbors,
            ).unsqueeze(1)
            weights = self.dropout(torch.softmax(logits, dim=-1))
            attended = torch.einsum("nhk,nkhd->nhd", weights, neighbor_v)

        if self.correction_heads:
            gate = 1.0 + query_residual[:, None, None]
            attended = torch.cat(
                (
                    attended[:, : self.heads - self.correction_heads],
                    attended[:, self.heads - self.correction_heads :] * gate,
                ),
                dim=1,
            )
        return self.out_proj(attended.reshape(n, self.d_model))

    def forward(
        self,
        tokens: torch.Tensor,
        coordinates: torch.Tensor,
        residual_hint: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        context_coordinates: torch.Tensor | None = None,
        context_residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.attend(
            tokens,
            coordinates,
            residual_hint,
            context_tokens=context_tokens,
            context_coordinates=context_coordinates,
            context_residual=context_residual,
        )


class TransformerBlock(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        d_model = int(config["d_model"])
        self.attention = PhysicsGuidedSparseAttention(config)
        self.norm_attention = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, int(config["ffn_width"])),
            nn.Tanh(),
            nn.Linear(int(config["ffn_width"]), d_model),
            nn.Dropout(float(config.get("dropout", 0.0))),
        )
        self.norm_ffn = nn.LayerNorm(d_model)

    def forward(
        self,
        tokens: torch.Tensor,
        coordinates: torch.Tensor,
        residual_hint: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        context_coordinates: torch.Tensor | None = None,
        context_residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self.norm_attention(
            tokens
            + self.attention(
                tokens,
                coordinates,
                residual_hint,
                context_tokens,
                context_coordinates,
                context_residual,
            )
        )
        return self.norm_ffn(tokens + self.feed_forward(tokens))

    def forward_context(
        self,
        context_tokens: torch.Tensor,
        context_coordinates: torch.Tensor,
        context_residual: torch.Tensor,
    ) -> torch.Tensor:
        context_tokens = self.norm_attention(
            context_tokens
            + self.attention.attend(
                context_tokens,
                context_coordinates,
                context_residual,
                context_tokens=context_tokens,
                context_coordinates=context_coordinates,
                context_residual=context_residual,
            )
        )
        return self.norm_ffn(context_tokens + self.feed_forward(context_tokens))


class APRPiT(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        model = config["model"]
        self.scales = config["scales"]
        self.physics = config["physics"]
        self.config = config
        self.velocity_conditioning = bool(model.get("velocity_conditioning", False))
        self.inlet_mode = config.get("boundary", {}).get("inlet_mode", "velocity")
        resolve_inlet_velocity(config)
        input_dim = int(model["input_dim"])
        output_dim = int(model["output_dim"])
        d_model = int(model["d_model"])
        self.spatial_dimensions = spatial_dimensions(config)
        self.coordinate_dimensions = self.spatial_dimensions + 1
        if self.spatial_dimensions == 2:
            self.field_names = ("u", "w", "pressure", "temperature", "smoke")
            expected_output_dim = 5
        elif self.spatial_dimensions == 3:
            self.field_names = ("u", "v", "w", "pressure", "temperature", "smoke")
            expected_output_dim = 6
        else:
            raise ValueError("model.spatial_dimensions must be 2 or 3")
        if input_dim != self.coordinate_dimensions + self.velocity_conditioning:
            raise ValueError("model.input_dim must equal space + time + optional V* conditioning")
        if output_dim != expected_output_dim:
            raise ValueError(
                f"model.output_dim must be {expected_output_dim} for "
                f"{self.spatial_dimensions} spatial dimensions"
            )

        self.fourier = FourierEncoding(
            input_dim,
            int(model["fourier_frequencies"]),
            float(model["fourier_sigma"]),
            int(config["seed"]),
        )
        self.point_embedding = nn.Linear(input_dim, d_model)
        self.position_embedding = nn.Linear(self.fourier.output_dim, d_model)
        self.blocks = nn.ModuleList(
            TransformerBlock(model) for _ in range(int(model["transformer_layers"]))
        )

        modulation_input = input_dim + 3
        modulation_output = 2 * d_model
        self.modulation = _mlp(
            modulation_input,
            int(model["modulation_width"]),
            int(model["modulation_layers"]),
            modulation_output,
        )
        self.point_skip = nn.Linear(input_dim, d_model)
        self.decoder = _mlp(
            d_model,
            int(model["mlp_width"]),
            int(model["mlp_layers"]),
            output_dim,
        )
        self.auxiliary_decoder = nn.Linear(d_model, 3)

        self.context_points = int(model.get("context_points", 0))
        self.residual_interpolation_k = int(model.get("residual_interpolation_k", 8))
        if self.context_points < 0:
            raise ValueError("model.context_points must be nonnegative")
        if self.context_points > 0:
            context_generator = torch.Generator(device="cpu").manual_seed(int(config["seed"]) + 1009)
            context_coordinates = latin_hypercube(
                self.context_points,
                self.coordinate_dimensions,
                context_generator,
            )
            self.register_buffer("context_coordinates", context_coordinates)
            self.register_buffer(
                "context_residual_hint",
                torch.zeros((self.context_points, 1), dtype=torch.float32),
            )

    @property
    def uses_fixed_context(self) -> bool:
        return self.context_points > 0

    def update_context_residuals(
        self,
        scores: torch.Tensor,
        *,
        mode: str = "quantile",
        quantile: float = 0.95,
        epsilon: float = 1.0e-8,
    ) -> torch.Tensor:
        if not self.uses_fixed_context:
            return scores.new_tensor(epsilon)
        flat = scores.detach().reshape(-1)
        if flat.shape[0] != self.context_points:
            raise ValueError(
                f"Context residual count mismatch: {flat.shape[0]} != {self.context_points}"
            )
        normalized, scale = normalize_residual_scores(
            flat,
            mode=mode,
            quantile=quantile,
            epsilon=epsilon,
        )
        self.context_residual_hint.copy_(
            normalized.reshape(self.context_points, 1).to(
                device=self.context_residual_hint.device,
                dtype=self.context_residual_hint.dtype,
            )
        )
        return scale

    def _estimate_query_residual(self, coordinates: torch.Tensor) -> torch.Tensor:
        if not self.uses_fixed_context:
            return coordinates.new_zeros(coordinates.shape[0], 1)
        ctx_residual = self.context_residual_hint.reshape(-1)
        if float(ctx_residual.max().detach()) <= 0.0:
            return coordinates.new_zeros(coordinates.shape[0], 1)
        query = coordinates.detach().to(dtype=ctx_residual.dtype)
        context = self.context_coordinates.detach().to(dtype=ctx_residual.dtype)
        k = min(max(1, self.residual_interpolation_k), context.shape[0])
        chunk = 1024
        parts: list[torch.Tensor] = []
        for start in range(0, query.shape[0], chunk):
            stop = min(start + chunk, query.shape[0])
            distances = torch.cdist(query[start:stop], context)
            nearest_dist, nearest_idx = torch.topk(distances, k=k, dim=1, largest=False)
            weights = 1.0 / (nearest_dist + 1.0e-4)
            weights = weights / weights.sum(dim=1, keepdim=True)
            parts.append(torch.sum(weights * ctx_residual[nearest_idx], dim=1, keepdim=True))
        return torch.cat(parts, dim=0).to(dtype=coordinates.dtype)

    def _encode_inputs(
        self,
        coordinates: torch.Tensor,
        speed: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = coordinates
        if self.velocity_conditioning:
            velocity_ref = float(self.scales["velocity"])
            condition = coordinates.new_full((coordinates.shape[0], 1), speed / velocity_ref)
            inputs = torch.cat((coordinates, condition), dim=-1)
        tokens = self.point_embedding(inputs) + self.position_embedding(self.fourier(inputs))
        return inputs, tokens

    def forward(
        self,
        coordinates: torch.Tensor,
        residual_hint: torch.Tensor | None = None,
        physics_features: torch.Tensor | None = None,
        *,
        inlet_velocity: float | None = None,
    ) -> dict[str, torch.Tensor]:
        if coordinates.ndim != 2 or coordinates.shape[1] != self.coordinate_dimensions:
            raise ValueError(f"coordinates must contain {self.coordinate_dimensions} time/space columns only")
        speed = resolve_inlet_velocity(self.config, inlet_velocity)
        velocity_ref = float(self.scales["velocity"])
        n = coordinates.shape[0]

        inputs, tokens = self._encode_inputs(coordinates, speed)
        if self.uses_fixed_context:
            ctx_coords = self.context_coordinates.to(dtype=coordinates.dtype)
            ctx_residual = self.context_residual_hint.to(dtype=coordinates.dtype)
            _, ctx_tokens = self._encode_inputs(ctx_coords, speed)
            query_residual = (
                self._estimate_query_residual(coordinates)
                if residual_hint is None
                else residual_hint
            )
            for layer_index, block in enumerate(self.blocks):
                tokens = block(
                    tokens,
                    coordinates,
                    query_residual,
                    ctx_tokens,
                    ctx_coords,
                    ctx_residual,
                )
                if layer_index + 1 < len(self.blocks):
                    ctx_tokens = block.forward_context(ctx_tokens, ctx_coords, ctx_residual)
        else:
            query_residual = (
                coordinates.new_zeros(n, 1) if residual_hint is None else residual_hint
            )
            for block in self.blocks:
                tokens = block(tokens, coordinates, query_residual)

        auxiliary_physics = torch.tanh(self.auxiliary_decoder(tokens))
        conditioning_physics = auxiliary_physics if physics_features is None else physics_features
        modulation = self.modulation(torch.cat((inputs, conditioning_physics), dim=-1))
        raw_gamma, beta = modulation.chunk(2, dim=-1)
        gamma = 1.0 + torch.tanh(raw_gamma)
        context = gamma * tokens + beta
        features = context + self.point_skip(inputs)
        raw = self.decoder(features)

        rho_ref = float(self.physics["ambient_density"])
        temperature_ref = float(self.scales["temperature"])
        smoke_ref = float(self.scales["smoke"])
        ambient_temperature = float(self.physics["ambient_temperature"])

        if self.spatial_dimensions == 2:
            physical = {
                "u": raw[:, 0:1] * velocity_ref,
                "w": raw[:, 1:2] * velocity_ref,
                "pressure": raw[:, 2:3] * rho_ref * velocity_ref**2,
                "temperature": ambient_temperature + raw[:, 3:4] * temperature_ref,
                "smoke": raw[:, 4:5] * smoke_ref,
            }
        else:
            physical = {
                "u": raw[:, 0:1] * velocity_ref,
                "v": raw[:, 1:2] * velocity_ref,
                "w": raw[:, 2:3] * velocity_ref,
                "pressure": raw[:, 3:4] * rho_ref * velocity_ref**2,
                "temperature": ambient_temperature + raw[:, 4:5] * temperature_ref,
                "smoke": raw[:, 5:6] * smoke_ref,
            }
        if self.velocity_conditioning and self.inlet_mode == "velocity":
            distance = coordinates[:, 1:2]
            velocity_names = ("u", "w") if self.spatial_dimensions == 2 else ("u", "v", "w")
            for name in velocity_names:
                physical[name] = distance * physical[name]
            physical["u"] = speed + physical["u"]
        physical.update(
            {
                "auxiliary_physics": auxiliary_physics,
                "normalized_output": raw,
            }
        )
        return physical
