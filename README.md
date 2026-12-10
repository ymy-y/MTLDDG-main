# MTLDDG-main
A PyTorch-based protein stability prediction project for predicting mutation-induced protein stability changes (ΔΔG). The project contains a multi-stage training and transfer-learning workflow, together with model evaluation, ablation experiments, attention-mechanism comparisons, and publication-style visualization scripts.

## Project overview

The repository is organized around three main modeling stages:

- **Z1**: base protein stability regression model training and testing.
- **Z2**: transfer-learning stage based on the Z1 model, including EC1 data splitting, training, testing, and layer-freezing strategies.
- **Z3**: further transfer learning and ablation experiments, including different attention configurations, direct Z1→Z3 transfer, visualization, and comparison experiments.

The model is implemented with PyTorch and uses tabular protein features as input. Evaluation includes common regression metrics such as R², RMSE, MAE, Pearson correlation coefficient (PCC), and Spearman correlation where applicable.


## Environment

The project is currently developed and checked with the following environment:

| Component | Version / status |
|---|---|
| Operating system | Windows |
| Python | 3.12.3 |
| pip | 24.0 |
| PyTorch | 2.4.1 |
| Current PyTorch build | CPU (`2.4.1+cpu`) |
| CUDA currently detected | No |

The source code automatically selects CUDA when available:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Therefore, both CPU and GPU environments can be used. For model training, especially repeated transfer-learning and ablation experiments, an NVIDIA GPU with a PyTorch/CUDA combination compatible with the local driver is recommended.

## Python dependencies

The main dependencies detected from the project source code and current development environment are:

The following versions were inspected in the current development environment; they are not a clean-install lockfile, and the complete training/testing workflow has not been rerun to validate this combination.

| Package | Installed version | Purpose |
|---|---:|---|
| `torch` | 2.4.1 | Neural-network training and inference |
| `numpy` | 1.26.4 | Numerical computation |
| `pandas` | 2.2.2 | CSV and tabular-data processing |
| `scikit-learn` | 1.4.2 | Data splitting, scaling, and regression metrics |
| `scipy` | 1.16.0 | Pearson/Spearman correlation and statistics |
| `matplotlib` | 3.8.4 | Model-result and publication-quality figures |
| `joblib` | 1.4.2 | Saving/loading feature and label scalers |
| `tqdm` | 4.66.4 | Training progress display |
| `Pillow` | 10.3.0 | Image processing used by visualization scripts |
| `biopython` | 1.85 | Protein sequence/structure-related processing |
| `seaborn` | 0.13.2 | Statistical visualization where required |

A compatible environment can be created with Conda:

```bash
conda create -n my_tqm_model python=3.12 -y
conda activate my_tqm_model
```

Install the general dependencies with:

```bash
pip install numpy==1.26.4 pandas==2.2.2 matplotlib==3.8.4 scikit-learn==1.4.2 scipy==1.16.0 joblib==1.4.2 tqdm==4.66.4 Pillow==10.3.0 biopython==1.85 seaborn==0.13.2
```

Then install PyTorch according to the intended hardware environment. A CPU-only environment may use a CPU PyTorch build; GPU users should install the PyTorch build matching their CUDA/driver configuration.

## Model workflow

### Z1 — base model

`Z1` trains the initial protein ΔΔG regression model. The training pipeline includes:

- feature and label preprocessing;
- feature standardization;
- PyTorch `DataLoader` construction;
- residual fully connected regression architecture;
- AdamW optimization;
- cosine annealing learning-rate scheduling;
- early stopping;
- checkpoint saving;
- training-history visualization;
- regression metric calculation.

The main entry point is:

```bash
python Z1/train_model.py
```

### Z2 — transfer learning

`Z2` performs the first transfer-learning stage using a pretrained model and a new dataset/domain. It includes model-weight loading, selective layer freezing, fine-tuning, testing, and result visualization.

Typical entry points include:

```bash
python Z2/train_transfer_ec1.py
python Z2/test_transfer_ec1.py
```

### Z3 — further transfer learning and ablation studies

`Z3` extends the transfer-learning workflow and contains experiments for:

- Z2→Z3 transfer learning;
- direct Z1→Z3 transfer while skipping Z2;
- layer-freezing strategies;
- attention-mechanism comparison;
- input/hidden/residual attention configurations;
- factorial and transfer ablation experiments;
- Nature-style result visualization and scatter plots.

Main training/testing scripts include:

```bash
python Z3/train_transfer_ec1_6.py
python Z3/test_transfer_ec1_6.py
```

Additional scripts under `Z3` reproduce specific ablation experiments and figures.

## Attention configurations

The Z3 experiments include several attention-related configurations. Current visualization/ablation scripts compare strategies such as:

- progressive triple attention (`SE / Gate / Diff`);
- lightweight dual attention (`SE / Gate`);
- late-focus/difference attention (`Diff only`);
- baseline model without attention.

These configurations are evaluated under consistent transfer-learning settings to compare their influence on ΔΔG prediction performance.

## Evaluation metrics

Depending on the experiment, model performance is evaluated with metrics including:

- coefficient of determination (R²);
- root mean squared error (RMSE);
- mean squared error (MSE);
- mean absolute error (MAE);
- Pearson correlation coefficient (PCC);
- Spearman rank correlation coefficient.

Prediction figures generally compare measured and predicted ΔΔG values and may include a 1:1 reference line and fitted regression line.

## Data and paths

Several experiment scripts currently contain absolute Windows paths such as:

```text
D:/MY_TQM_MODEL/...
```

If the repository is moved to another directory or machine, update these path arguments before running the corresponding scripts.

Large datasets, model checkpoints, generated experiment results, and structure files may not be suitable for source-control hosting. When distributing the project, confirm that all required datasets/checkpoints are available separately and that their redistribution licenses permit sharing.

## Reproducibility notes

For results that need to reproduce previously reported experiments as closely as possible:

1. Use the same Python and dependency versions listed above.
2. Use the same train/validation/test split files.
3. Keep model hyperparameters and layer-freezing settings unchanged.
4. Use the corresponding saved scaler files together with each trained model.
5. Record the hardware and PyTorch/CUDA version when running GPU experiments.
6. Be aware that CUDA kernels and stochastic neural-network operations can still introduce small numerical differences unless deterministic execution is explicitly configured.

## License

This project is distributed under the MIT License. See `LICENSE` for the full license text.

## Citation

If this repository accompanies a research paper, thesis, or other publication, add the final bibliographic citation here once the publication information is available.
