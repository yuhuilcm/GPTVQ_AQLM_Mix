"""Export and reconstruct GPTVQ lookup-table checkpoints.

The artifact stores codebooks and integer assignments separately from the
regular Hugging Face checkpoint. It is an interchange/research format, not an
optimized inference runtime format.
"""

from pathlib import Path
import json

import torch


def capture_vq_layer(gptq, layer):
    """Copy the final lookup tables for one already-quantized linear layer."""
    quantizer = gptq.quantizer
    if not getattr(gptq, "assignments", None):
        raise ValueError("No VQ assignments were captured for this layer")
    if getattr(gptq, "vq_svd_basis", None) is not None:
        return None

    if len(quantizer.all_centroids) != len(gptq.assignments):
        raise ValueError(
            "Codebook/assignment group count mismatch: "
            f"{len(quantizer.all_centroids)} vs {len(gptq.assignments)}"
        )

    weight = layer.weight.detach()
    internal_shape = tuple(weight.t().shape if layer.__class__.__name__ == "Conv1D" else weight.shape)
    matrix_rows, matrix_columns = internal_shape
    rows_per_group = matrix_rows // quantizer.groups_per_column
    groups = []

    for centroids, assignment_chunks in zip(quantizer.all_centroids, gptq.assignments):
        if not assignment_chunks:
            raise ValueError("Found an empty GPTVQ assignment group")
        if quantizer.n_centroids <= 2**8:
            index_dtype = torch.uint8
        elif quantizer.n_centroids <= 2**16:
            index_dtype = torch.uint16
        else:
            index_dtype = torch.int32
        indices = torch.cat(
            [x.detach().to("cpu", dtype=index_dtype) for x in assignment_chunks], dim=1
        )
        group_width = indices.shape[1] * quantizer.vq_dim // rows_per_group
        groups.append(
            {
                "codebook": centroids.detach().to("cpu").contiguous(),
                "indices": indices.contiguous(),
                "column_count": group_width,
            }
        )

    if sum(group["column_count"] for group in groups) != matrix_columns:
        raise ValueError(
            "Exported VQ groups do not cover the layer input dimension: "
            f"{sum(group['column_count'] for group in groups)} vs {matrix_columns}"
        )

    scales = getattr(gptq, "vq_scales", None)
    return {
        "weight_shape": tuple(weight.shape),
        "matrix_shape": internal_shape,
        "transposed": layer.__class__.__name__ == "Conv1D",
        "vq_dim": int(quantizer.vq_dim),
        "rows_per_group": int(rows_per_group),
        "groups": groups,
        "scales": None if scales is None else scales.detach().to("cpu").contiguous(),
    }


def save_vq_checkpoint(output_dir, model_name, model_config, run_args, layers):
    """Write the VQ tensors and a JSON manifest to ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"format": "gptvq_lookup_v1", "model_name": model_name, "layers": layers},
        output_dir / "vq_model.pt",
    )
    manifest = {
        "format": "gptvq_lookup_v1",
        "model_name": model_name,
        "model_config": model_config,
        "run_args": run_args,
        "layer_names": list(layers),
        "notes": [
            "vq_model.pt contains codebooks, compact integer indices, and optional VQ scales.",
            "This research artifact is not a drop-in Hugging Face checkpoint or optimized inference format.",
            "The output directory also contains a dense Hugging Face model when --output-dir is used.",
        ],
    }
    with (output_dir / "vq_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def reconstruct_layer_weight(layer_state):
    """Rebuild one dense weight matrix from the saved codebooks and indices."""
    rows, columns = layer_state["matrix_shape"]
    vq_dim = layer_state["vq_dim"]
    rows_per_group = layer_state["rows_per_group"]
    matrix = torch.empty((rows, columns), dtype=layer_state["groups"][0]["codebook"].dtype)
    column_start = 0

    for group in layer_state["groups"]:
        codebook = group["codebook"]
        indices = group["indices"].to(torch.long)
        values = torch.gather(codebook, 1, indices.unsqueeze(-1).expand(-1, -1, vq_dim))
        group_width = group["column_count"]
        values = values.reshape(rows, group_width)
        matrix[:, column_start : column_start + group_width] = values
        column_start += group_width

    if layer_state["scales"] is not None:
        matrix.mul_(layer_state["scales"].to(matrix.dtype))
    if layer_state["transposed"]:
        matrix = matrix.t()
    return matrix.reshape(layer_state["weight_shape"])

