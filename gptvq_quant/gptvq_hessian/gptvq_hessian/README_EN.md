# GPTVQ Original and Hessian-only Research Variants

This directory contains two independently runnable GPTVQ entry points: an upstream-style original variant and a Hessian-only modified variant. They share model loading, data utilities, and export helpers. Their GPTQ/VQ implementations remain separate, and the original entry point does not enable the Hessian-only distance weights.

## Files

| File | Purpose |
|---|---|
| `llama.py`, `gptq.py`, `vq_quant.py` | Original GPTVQ entry point and implementation |
| `llama_hessian.py`, `gptq_hessian.py`, `vq_quant_hessian.py` | Hessian-only entry point and implementation |
| `vq_export.py` | Save codebooks, indices, and scales; reconstruct a dense layer weight |
| `check_vq_export.py` | Compare sidecar reconstruction with the saved dense HF weights |
| `run_gptvq_original.sh` | Original launcher; edit settings at the top of the script |
| `run_gptvq_hessian.sh` | Hessian-only launcher with separate train and assignment metrics |
| `README.md`, `README_HESSIAN.md` | Upstream notes and Hessian modification record |
| `README_CN.md` | Chinese version of this guide |

Run the original variant with `python llama.py ...`. Run the Hessian-only variant with `python llama_hessian.py ...`. Use identical quantization settings in both runs except for the Hessian-specific metric options when comparing them.

## What gets saved

Pass `--output-dir DIR` to save two artifacts after quantization:

1. **Dense Hugging Face checkpoint**: `model.save_pretrained()` writes dense floating-point weights after GPTVQ lookup and GPTQ compensation, along with the tokenizer. Load it with `AutoModelForCausalLM.from_pretrained(DIR)` for PPL or downstream evaluation. The checkpoint remains dense FP16/BF16/FP32; its size and inference memory are not those of a compressed VQ model.
2. **VQ lookup sidecar**: `vq_model.pt` contains codebooks, integer indices, and optional scaling tensors for each quantized linear layer. `vq_manifest.json` records model and run metadata. Index tensors use an integer type sized for the codebook.

The sidecar is a research lookup-table format. It is not a Hugging Face checkpoint and does not include a high-performance VQ inference kernel. It preserves the codebooks and assignments and supports reconstruction of dense weights. With `--svd-rank`, the dense HF checkpoint is still saved, but sidecar export is skipped.

## Environment and data

Use the Python/PyTorch/Transformers/datasets environment expected by the upstream GPTVQ repository. The model argument accepts a Hugging Face model name or a local checkpoint. Calibration and PPL evaluation use `wikitext2` by default. If the dataset cache is unavailable, configure a local cache following upstream `datautils.py`. Select the GPU with `CUDA_VISIBLE_DEVICES`.

## Run the original variant

Start with the launcher. Edit `MODEL_PATH`, `GPU_ID`, and the quantization settings at the top of `run_gptvq_original.sh`, then run:

```bash
cd /path/to/gptvq_hessian
bash ./run_gptvq_original.sh
```

The defaults use a local Llama-2-7B path, WikiText-2, 128 calibration samples, 2D VQ, `wbits=2`, `groupsize=2048`, `columns-per-group=256`, and 100 K-means iterations. The model and VQ sidecar go to `outputs/llama2_7b_gptvq_original_w2d2/`; the run log is `run.log` inside that directory. Change `OUTPUT_DIR` before rerunning if you need to keep an earlier result.

You can also run the equivalent command directly. This example uses the same settings and enables the layer-end codebook M-step:

```bash
cd /path/to/gptvq_hessian
CUDA_VISIBLE_DEVICES=0 python llama.py /path/to/Llama-2-7b-hf wikitext2 \
  --use-vq --wbits 2 --vq-dim 2 \
  --groupsize 2048 --columns-per-group 256 \
  --kmeans-init-method mahalanobis --kmeans-iters 100 \
  --include-m-step \
  --output-dir ./outputs/llama2_7b_gptvq_original
```

`--output-dir` is optional. Without it, quantization and evaluation proceed without saving the model or sidecar.

## Run the Hessian-only variant

Edit `MODEL_PATH`, `GPU_ID`, `OUTPUT_DIR`, and the quantization settings at the top of `run_gptvq_hessian.sh`, then run:

```bash
cd /path/to/gptvq_hessian
bash ./run_gptvq_hessian.sh
```

By default, both `TRAIN_METRIC` and `ASSIGN_METRIC` are `rdiag2`, applying `1/R_jj^2` to EM training and final index selection after dynamic compensation. The log is written to `run.log` in the output directory. Set each metric to `original` or `rdiag2` in the script for ablations; keep all other settings matched with the original run.

For direct command-line use, the equivalent main settings are:

```bash
cd /path/to/gptvq_hessian
CUDA_VISIBLE_DEVICES=0 python llama_hessian.py /path/to/Llama-2-7b-hf wikitext2 \
  --use-vq --wbits 2 --vq-dim 2 \
  --groupsize 2048 --columns-per-group 256 \
  --kmeans-init-method mahalanobis --kmeans-iters 100 \
  --include-m-step \
  --vq-train-metric rdiag2 --vq-assign-metric rdiag2 \
  --output-dir ./outputs/llama2_7b_gptvq_hessian
```

The initial Hessian-only version requires `--vq-scaling-blocksize -1` (the default) and a `mahalanobis` or `kpp` initializer for weighted EM. For ablations, set `--vq-train-metric` and `--vq-assign-metric` independently to `original` or `rdiag2`. See `README_HESSIAN.md` for precise definitions.

## How to validate and evaluate

### 1. Validate VQ reconstruction

After the quantization command finishes, run:

```bash
cd /path/to/gptvq_hessian
python check_vq_export.py ./outputs/llama2_7b_gptvq_hessian
```

A successful run prints `PASS`. The default maximum absolute error tolerance is `1e-3`; change it with `--atol`. The script loads the dense HF model and `vq_model.pt`, reconstructs each layer using the saved lookup tables, and compares the result. Loading the full model requires sufficient CPU memory.

### 2. Evaluate PPL

The quantization entry point evaluates WikiText-2 PPL before exiting. Use the same model, calibration sample count and seed, sequence length, VQ settings, and evaluation dataset for both variants.

### 3. Evaluate downstream tasks

The dense HF checkpoint can be evaluated with `lm-evaluation-harness`:

```bash
lm_eval --model hf \
  --model_args pretrained=./outputs/llama2_7b_gptvq_hessian,dtype=auto \
  --tasks piqa,boolq,winogrande,hellaswag,arc_easy,arc_challenge \
  --device cuda:0 --batch_size auto
```

This evaluates the dense weights reconstructed from VQ lookups. It does not measure inference using a compressed VQ runtime.

## Modification record

### Hessian-only algorithm

The formulas and command-line settings are documented in `README_HESSIAN.md`. Main implementation points:

- `gptq_hessian.py`: derives `1/R_jj^2` from the diagonal of GPTQ's upper-triangular inverse-Hessian factor and passes it separately to EM training and online final assignment.
- `vq_quant_hessian.py`: applies metric weights per coordinate or per vector; the weighted M-step computes the corresponding weighted means.
- `llama_hessian.py`: exposes `--vq-train-metric`, `--vq-assign-metric`, and `--vq-metric-eps`.

### VQ export

- `gptq.py`, `gptq_hessian.py`: retain optional VQ scales and the SVD setting after quantization for the exporter; the default quantization calculations are unchanged by export.
- `llama.py`, `llama_hessian.py`: collect codebooks and assignments before releasing each quantizer; `--output-dir` saves the dense model and VQ sidecar together.
- `vq_export.py`: serializes codebooks, indices, and scales and implements `reconstruct_layer_weight()`.
- `check_vq_export.py`: compares reconstructed weights with the dense HF model layer by layer.
- Original and Hessian variants keep separate entry points, GPTQ files, and VQ files. They only share the exporter and upstream common modules.

## Limitations

- The sidecar stores lookup data; it is not a complete bit-packed inference model. Its file size should not be treated as the final deployed model size.
- `check_vq_export.py` uses `torch.load` to read the research artifact. Only load `vq_model.pt` from a trusted source.
- `--svd-rank` skips sidecar export but does not prevent saving the dense HF checkpoint.
- This change only organizes code and documentation. No environment was installed, and no quantization, PPL run, or downstream evaluation was executed; validate actual experiments on the target server.
