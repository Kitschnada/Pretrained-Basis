# PGSB: Pretrained-Guided Shared Basis for LoRA Model Merging

**NeurIPS 2026 · Poster**  
Muqing Liu<sup>†</sup>, Chongjie Si<sup>†</sup>, Zhuoya Liu, Yuheng Jia*  
<sup>†</sup> Equal contribution. * Corresponding author.

[Paper (arXiv)](https://arxiv.org/abs/2610.14558)  · [Citation](#citation)

PGSB merges LoRA adapters trained on different tasks from the same pretrained model. The choice of basis matters for methods like TIES, which trim small entries and resolve sign conflicts one coordinate at a time. PGSB uses the task updates to identify shared directions and the pretrained weights to choose coordinates within them.

[![Figure 1 from the paper. PGSB extracts shared left and right subspaces, refines their coordinates with the pretrained weights, and merges the projected task updates.](https://arxiv.org/html/2610.14558v1/nips.svg)](https://arxiv.org/html/2610.14558v1#S3.F1)

## Method

1. **Task-shared Subspace Extraction (TSE).** For each layer, PGSB builds shared left and right subspaces from all task updates using their compact LoRA factors. The singular values measure the strength of each direction across tasks.
2. **Pretrained-Coupled Coordinate Refinement (PCR).** PGSB projects the pretrained weight $W_0$ into these subspaces and weights both sides by their singular values. The singular vectors of this weighted matrix define the two merge bases $Q_L$ and $Q_R$.

PGSB expresses every task update $\Delta W_t$ in those coordinates, combines them with a merge operator $\mathcal{M}$, and maps the result back to the original layer.

$$
C_t = Q_L^\top \Delta W_t Q_R, \qquad
W_{\mathrm{merged}} = W_0 + Q_L\,\mathcal{M}(C_1,\ldots,C_T)\,Q_R^\top .
$$

## Results

These are the **TIES** results reported in the paper. Each score is the mean across tasks of `100 × merged accuracy / single-task accuracy`. The operator is the same in every column. **Full** applies TIES directly in the original weight coordinates.

| Backbone and tasks | Full | KnOTS | Core Space | PGSB |
| --- | ---: | ---: | ---: | ---: |
| CLIP ViT-B/32 · 8 vision tasks | 63.98 | 64.54 | 68.34 | **72.28** |
| CLIP ViT-L/14 · 8 vision tasks | 75.18 | 76.09 | 78.17 | **79.23** |
| Llama 3 8B · 6 NLI tasks | 91.09 | 92.72 | 92.86 | **93.73** |

On ViT-B/32, changing from Full to PGSB improves the mean normalized accuracy by **8.30 percentage points**. Per-task scores and additional operators appear in [Table 2](https://arxiv.org/html/2610.14558v1#S4.T2), [Table 3](https://arxiv.org/html/2610.14558v1#S4.T3), and [Table 4](https://arxiv.org/html/2610.14558v1#S4.T4).

## Quick start

### Preview the ViT-B/32 comparison

```bash
git clone https://github.com/Kitschnada/Pretrained-Basis.git
cd Pretrained-Basis
conda env create -f environment.yml
conda activate pgsb
bash run_experiments.sh --model vit-b32 --spaces all --methods ties --dry-run
```

The preview prints one evaluation command per merge space. It runs on CPU and requires no checkpoints or datasets. The [Conda environment](environment.yml) pins the dependencies for evaluation, including Python 3.9 and PyTorch 2.0.1.

### Evaluate on the eight vision tasks

For the paper's EuroSAT split, point `--eurosat-split-dir` to the original `train.txt`, `val.txt`, and `test.txt` manifests, each listing one `class/filename.jpg` per line. If you already have `data/EuroSAT_splits/`, omit that option.

```bash
python -m dataset.prepare --tasks vision --data-root ./data --include-train \
  --eurosat-split-dir /path/to/original/eurosat/manifests
python dataset/parsing/generate_clip_heads.py --config vit_b32.py --data-root ./data
bash run_experiments.sh --model vit-b32 --spaces all --methods ties \
  --data-root ./data --run-id vitb_ties
```

Generating CLIP heads initializes both train and test loaders, so the preparation command includes the training files. With existing heads, you can skip head generation and omit `--include-train`.

The launcher selects hyperparameters on the validation splits, then evaluates on the test splits. For the PGSB run above, `results/main/vitb_ties/vit-b32/pgsb_ties_linearsearch/result.json` contains the selected parameters and test metrics. The adjacent `result.search.jsonl` records the validation candidates.

The repository does not include the historical EuroSAT manifests. The optional `--eurosat-protocol torchgeo` prepares a different split. For that split, supply a matching EuroSAT single-task baseline with `--baseline-json` or select raw accuracy with `--allow-missing-baselines`. See the [dataset guide](dataset/README.md).

## Other experiments

The released configurations use rank-16 LoRA adapters. The vision tasks are Cars196, DTD, EuroSAT, GTSRB, MNIST, RESISC45, SUN397, and SVHN. The natural language inference (NLI) tasks are SNLI, MNLI, SICK, QNLI, RTE, and SciTail.

| Launcher model | Adapters and evaluation heads |
| --- | --- |
| [`vit-b32`](configs/vit_b32.py) and [`vit-l14`](configs/vit_l14.py) | Original KnOTS Hub adapters. Generate CLIP heads with `vit_b32.py` or `vit_l14.py` to match the backbone. |
| [`llama3-8b`](configs/llama3_8b.py) | Original KnOTS Hub adapters and the included [NLI heads](heads.pt). Use a Hugging Face account with access to the base model, or pass a complete local snapshot with `--model-path`. |
| [`siglip`](configs/siglip.py) | Local adapters under `checkpoints/siglip/checkpoints/` and matching heads under `data/siglip_heads/google--siglip-base-patch16-224/`. Supply single-task baselines for normalized scores. |

For **PGSB + TIES on Llama 3 8B**, use the same NLI cache for preparation and evaluation.

```bash
python -m dataset.prepare --tasks nli --nli-data-cache ./data/datasets
bash run_experiments.sh --model llama3-8b --spaces pgsb --methods ties \
  --nli-data-cache ./data/datasets --run-id llama_nli
```

- **Merge space.** Choose `full`, `knots`, `core`, or `pgsb`. Use `--spaces all` to compare all four. See [task_merger.py](task_merger.py).
- **Merge operator.** Choose `tv` (Task Arithmetic), `ties`, `dare-ties`, `tsv`, or `cart`. Add `--isotropize` for Iso-C. The shorthand `--methods iso-c` applies Iso-C to Task Arithmetic. See [merging_functions.py](merging_functions.py).
- **Evaluation.** The default `linearsearch` mode selects parameters on validation data. For fixed TIES parameters, use `--mode direct --scaling-coeffs 0.6 --top-k 10`. To shard NLI evaluation across two GPUs, add `--gpu 0,1 --model-parallel-gpus 2`.
- **Custom checkpoints.** Use `--checkpoint-root` for local adapters, `--head-root` for vision heads, and `--nli-head-path` for NLI heads. For SigLIP or custom adapters, pass `--baseline-json` with per-task accuracies in percent, or provide each adapter's `manifest.json` with fractional `test.accuracy`. See the [configuration guide](configs/README.md).
- **Restarting a run.** The launcher skips completed cases with matching settings. Give a changed or incomplete case a new `--run-id` to preserve earlier results. Run `bash run_experiments.sh --help` for all options.

## Citation

```bibtex
@misc{liu2026pgsbpretrainedguidedsharedbasis,
      title={PGSB: Pretrained-Guided Shared Basis for LoRA Model Merging}, 
      author={Muqing Liu and Chongjie Si and Zhuoya Liu and Yuheng Jia},
      year={2026},
      eprint={2610.14558},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2610.14558}, 
}
```

## Acknowledgements and license

This implementation builds on [Core Space Merging](https://github.com/apanariello4/core-space-merging) and [KnOTS](https://github.com/gstoica27/KnOTS). We thank their authors for releasing their code, checkpoints, and evaluation protocols. The repository retains the [Apache-2.0 license](LICENSE).