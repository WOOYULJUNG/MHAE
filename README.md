# Modern Hopfield Autoencoder (MHAE)

PyTorch code for the Modern Hopfield Autoencoder, an autoencoder whose latent code is refined by modern Hopfield dynamics before decoding.

## Model

The encoder maps an image $x$ to a latent $z_0 = \tanh(f_\theta(x))$.
The latent is then updated $K$ times against a learnable codebook $\{\xi_i\}_{i=1}^{P}$:

$$z_{t+1} = \sum_{i=1}^{P} \mathrm{softmax}_i\big(\beta \, \mathrm{sim}(z_t + \epsilon_t, \xi_i)\big) \, \xi_i, \qquad \epsilon_t \sim \mathcal{N}(0, \sigma^2 I) \text{ during training only.}$$

The decoder reconstructs the image from $z_K$.
The similarity is cosine similarity by default, or negative squared Euclidean distance.
For the first `decay_step` epochs, a sliced-Wasserstein term pulls the similarity scores of the last update toward a uniform distribution, which keeps the codebook from collapsing onto a few patterns.
Codebook usage is reported as the perplexity of the argmax pattern.

## Files

| File | Content |
| --- | --- |
| `model/mhae.py` | Hopfield update (`Hopfield`) and latent refinement with the sliced-Wasserstein term (`MH_update`) |
| `model/models.py` | Convolutional encoders and decoders for MNIST and CIFAR-10; MHAE and the AE, VAE and VQ-VAE baselines |
| `datasets.py` | MNIST and CIFAR-10 loaders, with optional input corruption for the denoising baseline |
| `main.py` | Training on the full dataset, then reconstruction (MSE, PSNR, SSIM) and linear-probe accuracy under input corruption |
| `recall.py` | Associative recall: store $n$ images and restore them from corrupted inputs; compares MHAE with a pixel-space modern Hopfield network and an AE |
| `utils.py` | Loss, corruption functions, metrics and figures |

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.10 and PyTorch 2.4.
MNIST and CIFAR-10 are downloaded to `data/` on first use.

## Usage

### Robust representations

```bash
python main.py --dataset mnist   --model_name MHAE --epochs 100
python main.py --dataset cifar10 --model_name MHAE --epochs 100
```

Baselines use `--model_name AE`, `VAE`, `VQVAE` or `DAE` (an AE trained on Gaussian-corrupted inputs).
After training, every model is evaluated on clean inputs and under Gaussian noise, bottom masking, salt-and-pepper noise and block masking.
Metrics are appended to `figures/table/<dataset>/<csv_name>.csv`, and the checkpoint is saved to `pt/<dataset>_<model_name>/`.

With a saved checkpoint, `--v_pca`, `--v_tsne`, `--v_umap`, `--v_energy` and `--v_iteration` draw the latent space, the energy along the Hopfield updates and the query trajectories.

### Associative recall

```bash
python recall.py --dataset MNIST   --model_name MHAE --n_samples 500
python recall.py --dataset CIFAR10 --model_name MHAE --n_samples 100
```

The model is trained on the first `n_samples` training images and then given the same images with random pixel dropout or with the bottom rows masked (`--p_noise`, default 0.3).
An image counts as recalled when the per-pixel MSE to the original is below `--mse_threshold` (default 0.01).
Baselines use `--model_name MHN` or `AE`.
Results are appended to `figures/table/<csv_name>/results.csv`.

### Main options

| Option | Meaning | Default |
| --- | --- | --- |
| `--num_pattern` | codebook size $P$ | 1024 |
| `--hop_iter` | number of Hopfield updates $K$ | 10 (`main.py`), 5 (`recall.py`) |
| `--beta` / `--beta_mhae` | inverse temperature $\beta$ | 10 |
| `--znoise` | latent noise $\sigma$ during training | 0.05 |
| `--distance_metric` | `cos` or `euclidean` | `cos` |
| `--kl_cost` | weight of the sliced-Wasserstein term | 1.0 |
| `--decay_step` | epoch after which the sliced-Wasserstein term is switched off | 50 (`main.py`) |

## License

MIT
