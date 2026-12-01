import os
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import silhouette_score

from datasets import *
from model.models import *

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def get_data(dataset, batch_size, augment, augment_ratio):
    if dataset == 'cifar10':
        train = CIFARDataset(dataroot='data', isTrain=True, download=True, augment=augment, augment_ratio=augment_ratio)
        test = CIFARDataset(dataroot='data', isTrain=False, download=True, augment='None')

    elif dataset == 'mnist':
        train = MNISTDataset(dataroot='data', isTrain=True, download=True, augment=augment, augment_ratio=augment_ratio)
        test = MNISTDataset(dataroot='data', isTrain=False, download=True, augment='None')

    train_loader = torch.utils.data.DataLoader(
        train, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )
    return train_loader, test_loader

def get_model(args, ae=False):
    model_name = args.model_name
    if ae:
        model_name = 'AE'
    if args.dataset in ['mnist', 'fashionmnist']:
        if model_name == 'MHAE':
            model = MNISTConvMHAE(
                args=args,
            ).to(args.device)

        elif model_name in ['AE', 'DAE']:
            model = MNISTConvAE(
                feature_dim=32,
                code_dim=args.latent_dim* args.num_head
            ).to(args.device)

        elif model_name == 'VAE':
            model = MNISTConvVAE(
                feature_dim=32,
                code_dim=args.latent_dim* args.num_head
            ).to(args.device)

        elif model_name == 'VQVAE':
            model = MNISTConvVQVAE(
                feature_dim=32,
                code_dim=args.latent_dim,
                num_embeddings=args.num_pattern,
            ).to(args.device)

    elif args.dataset == 'cifar10':
        if model_name == 'MHAE':
            model = CIFARConvMHAE(
                args=args,
            ).to(args.device)
        elif model_name in ['AE', 'DAE']:
            model = CIFARConvAE(
                feature_dim=32,
                code_dim=args.latent_dim* args.num_head
            ).to(args.device)
        elif model_name == 'VAE':
            model = CIFARConvVAE(
                feature_dim=32,
                code_dim=args.latent_dim* args.num_head
            ).to(args.device)
        elif model_name == 'VQVAE':
            model = CIFARConvVQVAE(
                feature_dim=32,
                code_dim=args.latent_dim,
                num_embeddings=args.num_pattern,
            ).to(args.device)

    return model

def get_loss(args, recon_batch, img_y, loss_dict, batch_idx, epoch, loss_function, total_length): 
    mse_loss = loss_function(recon_batch, img_y)
    loss = mse_loss/ args.batch_size
    log_parts = [f'mse: {mse_loss:.6f}']
    if epoch > args.decay_step and args.model_name == 'MHAE':
        args.al_cost = args.div_cost = args.kl_cost = 0.0
    weight_map = {'align': args.al_cost, 'kl': args.kl_cost, 'div': args.div_cost}
    if loss_dict is not None:
        for key, weight in weight_map.items():
            if key in loss_dict:
                current_loss = loss_dict[key] * weight
                loss += current_loss/ args.batch_size
                log_parts.append(f'{key}: {current_loss:.6f}')
        if 'perplexity' in loss_dict:
            log_parts.append(f'perplexity: {loss_dict["perplexity"]:.6f}')
    if batch_idx % 100 == 0 and batch_idx > 0:
        progress = 100. * batch_idx * len(img_y) / total_length
        print(f'Train Epoch: {epoch} [{batch_idx * len(img_y)}/{total_length} ({progress:.0f}%)] | ' + ' | '.join(log_parts))
    return loss

def apply_noise(data, noise_type='gaussian', noise_std=0.05, mask_ratio=0.3):
    if noise_type == 'none':
        return data
    elif noise_type == 'gaussian':
        return data + noise_std * torch.randn_like(data)
    elif noise_type == 'mask':
        noisy = data.clone()
        b, c, h, w = data.size()
        cutoff = int(h * mask_ratio)  
        noisy[:, :, h - cutoff:, :] = 0  
        return noisy
    elif noise_type == 'saltpepper':
        rand = torch.rand_like(data)
        noisy = data.clone()
        noisy[rand < mask_ratio / 2] = 0.0   
        noisy[rand > 1 - mask_ratio / 2] = 1.0  
        return noisy
    elif noise_type == 'block':
        b, c, h, w = data.size()
        total_patches = 16
        patch_size = h // 4
        noisy = data.clone()
        num_mask = int(total_patches * mask_ratio)
        mask_indices = random.sample(range(total_patches), num_mask)
        for idx in mask_indices:
            row = idx // 4 
            col = idx % 4
            start_row = row * patch_size
            start_col = col * patch_size
            noisy[:, :, start_row:start_row + patch_size, start_col:start_col + patch_size] = 0.0
        return noisy
    else:
        raise ValueError(f"Unknown noise_type: {noise_type}")
    
def save_metrics_to_csv(dataset, model_name, csv_name, name, metrics, acc, noise_type, noise_ratio):
    row = {
        "Model": model_name,
        "Experiment": name,
        "NoiseType": noise_type,
        "NoiseRatio": noise_ratio,
        "MSE": metrics["MSE"],
        "PSNR": metrics["PSNR"],
        "SSIM": metrics["SSIM"],
        "Accuracy": acc
    }

    csv_path = os.path.join(f"figures/table/{dataset}", f"{csv_name}.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, mode="a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()  
        writer.writerow(row)


def get_figure_reconstructions_all(args, name, noise_type, noise_ratio, reconstructions, originals,
                               noisy_reconstructions, noisy_originals):
    dataset = args.dataset
    model_name = args.model_name
    reconstructions = torch.cat(reconstructions, dim=0)
    originals = torch.cat(originals, dim=0)
    noisy_reconstructions = torch.cat(noisy_reconstructions, dim=0)
    noisy_originals = torch.cat(noisy_originals, dim=0)

    if dataset.lower() in ['mnist', 'fashionmnist']:
        channels, img_size = 1, 28
        denorm = lambda x: x
    elif dataset.lower() == 'cifar10':
        channels, img_size = 3, 32
        denorm = lambda x: x * 0.5 + 0.5
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    def tensor_to_numpy(t):
        return denorm(t.view(-1, channels, img_size, img_size).cpu()).permute(0, 2, 3, 1).numpy()

    recon_np = tensor_to_numpy(reconstructions)
    orig_np = tensor_to_numpy(originals)
    noisy_recon_np = tensor_to_numpy(noisy_reconstructions)
    noisy_orig_np = tensor_to_numpy(noisy_originals)

    N = orig_np.shape[0]
    mse_list, psnr_list, ssim_list = [], [], []
    for i in range(N):
        x, x_hat = orig_np[i], noisy_recon_np[i]
        if channels == 1:
            x = x.squeeze()
            x_hat = x_hat.squeeze()
        mse_list.append(mean_squared_error(x, x_hat))
        psnr_list.append(peak_signal_noise_ratio(x, x_hat, data_range=1.0))
        ssim_list.append(structural_similarity(
            x, x_hat,
            channel_axis=-1 if channels == 3 else None,
            data_range=1.0
        ))

    mse = np.mean(mse_list)
    psnr = np.mean(psnr_list)
    ssim = np.mean(ssim_list)

    metrics = {"MSE": mse, "PSNR": psnr, "SSIM": ssim}
    print(f"[Metrics] MSE: {mse:.4f}, PSNR: {psnr:.2f}, SSIM: {ssim:.4f}")

    rows = [
        ("Original", orig_np),
        ("Reconstructed", recon_np),
        ("Noisy Input", noisy_orig_np),
        ("Noisy Recon", noisy_recon_np),
    ]

    plt.figure(figsize=(10 * 2, len(rows) * 2))

    plt.rcParams.update({
        'font.size': 14,        
        'axes.titlesize': 16,  
        'axes.labelsize': 14, 
        'xtick.labelsize': 12,  
        'ytick.labelsize': 12,  
        'legend.fontsize': 12,  
    })

    for row_idx, (title, images) in enumerate(rows):
        for col_idx in range(10):
            plt_idx = row_idx * 10 + col_idx + 1
            plt.subplot(len(rows), 10, plt_idx)
            img = np.clip(images[col_idx], 0, 1)
            if channels == 1:
                plt.imshow(img.squeeze(), cmap='gray')
            else:
                plt.imshow(img)
            plt.axis('off')
            if col_idx == 0:
                plt.text(-20, img_size // 2, title, fontsize=12, va='center', ha='right')

    plt.tight_layout()
    save_dir = f'figures/reconstructions/{dataset}_{model_name}/{name}'
    os.makedirs(save_dir, exist_ok=True)

    # Save image grid
    plt.savefig(f'{save_dir}/{noise_type}_{noise_ratio}.png', bbox_inches='tight')
    plt.show()

    return metrics

def get_figure_latent(args, name, model, train_loader):
    if args.model_name == 'MHN':
        print("Latent visualization not supported for MHN model.")
        return
    zs, labels = extract_latent_features(args, model, train_loader, args.device)
    z_np = zs.detach().cpu().numpy()
    y_np = labels.detach().cpu().numpy()

    pca3 = PCA(n_components=3)
    z_pca3 = pca3.fit_transform(z_np)

    save_dir = os.path.join('figures', 'latent', f"{args.dataset}_{args.model_name}")
    os.makedirs(save_dir, exist_ok=True)

    fig = plt.figure(figsize=(6, 5))

    plt.rcParams.update({
        'font.size': 14,        
        'axes.titlesize': 16, 
        'axes.labelsize': 14,   
        'xtick.labelsize': 12,  
        'ytick.labelsize': 12,  
        'legend.fontsize': 12,  
    })

    ax = fig.add_subplot(1, 1, 1, projection='3d')

    num_classes = len(np.unique(y_np))
    for class_id in np.unique(y_np):
        idx = y_np == class_id
        ax.scatter(z_pca3[idx, 0], z_pca3[idx, 1], z_pca3[idx, 2],
                c=[class_id]*np.sum(idx), cmap='tab10',
                vmin=0, vmax=num_classes-1,
                label=f"Class {class_id}", s=5)

    ax.set_title('')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])  
    ax.set_xlabel(''); ax.set_ylabel(''); ax.set_zlabel('') 

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"{name}_latent.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved latent visualization to {out_path}")

def extract_latent_features(args, model, data_loader, device, noise_type=None, noise_ratio=0.0):
    model.eval()
    zs, labels = [], []
    with torch.no_grad():
        for x, _, label in data_loader:
            if noise_type is not None:
                x = apply_noise(x, noise_type=noise_type, noise_std=noise_ratio,
                                mask_ratio=noise_ratio)
            x = x.to(device)
            if args.model_name in ['AE', 'DAE']:
                z_e = model.encoder(x)
                z = z_e
            elif args.model_name == 'VAE':
                z_e = model.encoder(x)
                z, _ = torch.chunk(z_e, 2, dim=1)
            elif args.model_name == 'VQVAE':
                z_e = model.encoder(x)
                z, _, _ = model.quantizer(z_e)
            elif args.model_name == 'MHAE':
                z_e = model.encoder(x)
                z, _ = model.mh_update(z_e, eval=True)
            zs.append(z.detach().cpu())
            labels.append(label.cpu())
    zs = torch.cat(zs, dim=0).to(device)
    labels = torch.cat(labels, dim=0).to(device)
    return zs, labels

def get_figure_tsne(args, name, model, train_loader):
    if args.model_name == 'MHN':
        print("Latent visualization not supported for MHN model.")
        return

    zs, labels = extract_latent_features(args, model, train_loader, args.device)
    z_np = zs.detach().cpu().numpy()
    y_np = labels.detach().cpu().numpy()

    tsne = TSNE(n_components=2, init='pca', random_state=42, perplexity=30)
    z_tsne = tsne.fit_transform(z_np)

    save_dir = os.path.join('figures', 'latent_tsne', f"{args.dataset}_{args.model_name}")
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(6, 5))

    plt.rcParams.update({
        'font.size': 14,       
        'axes.titlesize': 16,  
        'axes.labelsize': 14,   
        'xtick.labelsize': 12,  
        'ytick.labelsize': 12,
        'legend.fontsize': 12, 
    })

    for class_id in np.unique(y_np):
        idx = y_np == class_id
        plt.scatter(z_tsne[idx, 0], z_tsne[idx, 1], label=f"Class {class_id}", cmap='tab10', s=5)
    plt.xticks([]); plt.yticks([])
    plt.tight_layout()

    out_path = os.path.join(save_dir, f"{name}_tsne.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved t-SNE visualization to {out_path}")

def get_figure_umap(args, name, model, train_loader):
    if args.model_name == 'MHN':
        print("Latent visualization not supported for MHN model.")
        return

    # 1) Extract latents and labels
    zs, labels = extract_latent_features(args, model, train_loader, args.device)
    z_np = zs.detach().cpu().numpy()
    y_np = labels.detach().cpu().numpy()

    # 2) UMAP
    reducer = umap.UMAP(n_components=2, random_state=42)
    z_umap = reducer.fit_transform(z_np)

    # 3) Prepare save directory
    save_dir = os.path.join('figures', 'latent_umap', f"{args.dataset}_{args.model_name}")
    os.makedirs(save_dir, exist_ok=True)

    # 4) Create the figure
    plt.subplots(figsize=(6,6))

    plt.rcParams.update({
        'font.size': 14,        
        'axes.titlesize': 16,   
        'axes.labelsize': 14,  
        'xtick.labelsize': 12,  
        'ytick.labelsize': 12,  
        'legend.fontsize': 12, 
    })

    for class_id in np.unique(y_np):
        idx = y_np == class_id
        plt.scatter(z_umap[idx, 0], z_umap[idx, 1], label=f"Class {class_id}", cmap='tab10', s=5)
    plt.xticks([]); plt.yticks([])
    plt.legend()
    plt.tight_layout()

    # 5) Save
    out_path = os.path.join(save_dir, f"{name}_umap.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved UMAP visualization to {out_path}")

def get_figure_iteration(args, name, model, train_loader, noise_type='none', noise_ratio=0.0):
    assert args.model_name == 'MHAE', "Only supported for MHAE models."

    model.eval()
    device = args.device
    dataset = args.dataset
    model_name = args.model_name

    for x, _, _ in train_loader:
        x = x.to(device)
        break  

    x_noise = apply_noise(x, noise_type=noise_type, noise_std=noise_ratio, mask_ratio=noise_ratio)

    with torch.no_grad():
        z_0 = model.encoder(x_noise)
        z_0 = z_0.view(-1, model.mh_update.num_head, model.mh_update.code_dim)
        z_0 = torch.tanh(z_0)

        zs = [z_0]
        for _ in range(model.mh_update.hop_iter):
            z_next, _, _ = model.mh_update.hopfield(zs[-1], eval=True)
            zs.append(z_next)

    decoded_images = []
    for z_t in zs:
        z_flat = z_t.reshape(-1, model.mh_update.code_dim * model.mh_update.num_head)
        recon = model.decoder(z_flat)
        decoded_images.append(recon.cpu().detach().numpy())

    channels, img_size = (1, 28) if dataset in ['mnist', 'fashionmnist'] else (3, 32)
    denorm = lambda x: x if channels == 1 else (x * 0.5 + 0.5)
    x_noise = denorm(x_noise.cpu().detach().numpy()).reshape(-1, channels, img_size, img_size)
    x = denorm(x.cpu().detach().numpy()).reshape(-1, channels, img_size, img_size)

    def img_grid_row(images, n=10):
        imgs = images[:n]
        return [np.clip(img.transpose(1, 2, 0), 0, 1) for img in imgs]
    
    x = img_grid_row(x, n=10)
    x_noise = img_grid_row(x_noise, n=10)

    num_iter = len(decoded_images)
    n_cols = 10
    plt.figure(figsize=(n_cols, num_iter + 2))


    plt.rcParams.update({
        'font.size': 14,        
        'axes.titlesize': 16,  
        'axes.labelsize': 14, 
        'xtick.labelsize': 12,  
        'ytick.labelsize': 12,  
        'legend.fontsize': 12,  
    })

    for col in range(n_cols):
        ax = plt.subplot(num_iter + 2, n_cols, col + 1)
        img = x[col].squeeze()
        ax.imshow(img if channels == 3 else img, cmap='gray' if channels == 1 else None)
        ax.axis('off')
        if col == 0:
            ax.text(-0.15, 0.5, "GT", va='center', ha='right',
                transform=ax.transAxes, fontsize=12)

    for col in range(n_cols):
        ax = plt.subplot(num_iter + 2, n_cols, n_cols + col + 1)
        img = x_noise[col].squeeze()
        ax.imshow(img if channels == 3 else img, cmap='gray' if channels == 1 else None)
        ax.axis('off')
        if col == 0:
            label = f"Noisy" if noise_type != 'none' else "Original"
            ax.text(-0.15, 0.5, label, va='center', ha='right',
                    transform=ax.transAxes, fontsize=12)

    for row in range(num_iter):
        row_imgs = img_grid_row(denorm(decoded_images[row]))
        for col in range(n_cols):
            ax = plt.subplot(num_iter + 2, n_cols, (row + 2) * n_cols + col + 1)
            img = row_imgs[col].squeeze()
            ax.imshow(img if channels == 3 else img, cmap='gray' if channels == 1 else None)
            ax.axis('off')
            if col == 0:
                ax.text(-0.15, 0.5, f"Iter {row}", va='center', ha='right',
                    transform=ax.transAxes, fontsize=12)


    save_dir = os.path.join('figures', 'iterations', f"{dataset}_{model_name}")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{name}_{noise_type}_{noise_ratio}.png")

    plt.subplots_adjust(left=0.08)     
    plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.close()
    print(f"Saved iteration visualization {noise_type} {noise_ratio} to {save_path}")


def energy_cos(q, codebook, beta):
    assert q.shape[1] == 1 and codebook.shape[1] == 1, "only num_head=1 is supported"

    q_exp = q.squeeze(1) 
    cb_exp = codebook.squeeze(1)  
    q_norm = F.normalize(q_exp, p=2, dim=-1)       
    cb_norm = F.normalize(cb_exp, p=2, dim=-1)  

    sim = q_norm @ cb_norm.T
    logZ = torch.logsumexp(beta * sim, dim=-1)
    return -logZ / beta  


def get_figure_energy(args, name, model, train_loader):
    assert args.model_name == 'MHAE', "Only supported for MHAE models."
    model.eval()

    for x, _, label in train_loader:
        x = x.to(args.device)
        label = label.to(args.device)
        break

    with torch.no_grad():
        z_0 = model.encoder(x)  
        z_0 = z_0.view(-1, model.mh_update.num_head, model.mh_update.code_dim)
        z_0 = torch.tanh(z_0)

        zs = [z_0]
        energies = []
        silhouettes = []

        codebook = model.mh_update.hopfield.codebook
        energy = energy_cos(z_0, codebook, args.beta).mean().item()
        energies.append(energy)

        for _ in range(model.mh_update.hop_iter):
            z_next, _, _ = model.mh_update.hopfield(zs[-1], eval=True)
            zs.append(z_next)

            energy = energy_cos(z_next, codebook, args.beta).mean().item()
            energies.append(energy)

            z_flat = z_next.mean(dim=1)  
            try:
                sil = silhouette_score(z_flat.cpu().numpy(), label.cpu().numpy())
            except Exception as e:
                sil = float('nan')
            silhouettes.append(sil)

    plt.figure(figsize=(6, 4), constrained_layout=True)

    plt.rcParams.update({
        'font.size': 14,        
        'axes.titlesize': 16,  
        'axes.labelsize': 14,  
        'xtick.labelsize': 12,  
        'ytick.labelsize': 12,  
        'legend.fontsize': 12,  
    })
    
    plt.plot(range(0, model.mh_update.hop_iter + 1), energies, marker='o')
    plt.xlabel('Hopfield Iteration')
    plt.ylabel('Energy')
    plt.title('Modern Hopfield Energy per Iteration')
    plt.grid(True)

    save_dir = os.path.join('figures', 'energy', f"{args.dataset}_{args.model_name}")
    os.makedirs(save_dir, exist_ok=True)
    save_path_energy = os.path.join(save_dir, f"{name}.png")
    plt.savefig(save_path_energy, dpi=300)
    plt.close()
    print(f"Saved energy plot to {save_path_energy}")

    plt.figure(figsize=(6, 4), constrained_layout=True)

    plt.rcParams.update({
        'font.size': 14,        
        'axes.titlesize': 16,   
        'axes.labelsize': 14,  
        'xtick.labelsize': 12, 
        'ytick.labelsize': 12, 
        'legend.fontsize': 12,  
    })

    plt.plot(range(0, model.mh_update.hop_iter), silhouettes, marker='o', color='purple')
    plt.xlabel('Hopfield Iteration')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score per Iteration')
    plt.grid(True)

    save_dir = os.path.join('figures', 'silhouette', f"{args.dataset}_{args.model_name}")
    os.makedirs(save_dir, exist_ok=True)
    save_path_sil = os.path.join(save_dir, f"{name}.png")
    plt.savefig(save_path_sil, dpi=300)
    plt.close()
    print(f"Saved silhouette score plot to {save_path_sil}")    

def get_figure_query_trajectory(reducer, zs0_umap, args, name, model, train_loader,
                                noise_type='gaussian', noise_ratio=0.05):

    assert args.model_name == 'MHAE', "Only for MHAE models"
    device = args.device
    model.eval()
    H, D = model.mh_update.num_head, model.mh_update.code_dim

    if reducer is None or zs0_umap is None:
        print(f"{noise_type} {noise_ratio} UMAP reducer or initial latents not provided, extracting from train set...")
        zs0, _ = extract_latent_features(
            args, model, train_loader, device,
            noise_type=noise_type, noise_ratio=noise_ratio
        )
        zs0 = zs0.view(-1, H, D).to(device)
        zs0_flat = zs0.reshape(zs0.size(0), -1).cpu().numpy()  

        reducer = umap.UMAP(n_components=2, random_state=42)
        zs0_umap = reducer.fit_transform(zs0_flat)
    else:
        print(f"{noise_type} {noise_ratio} Using provided UMAP reducer and initial latents.")

    for znoise in [True, False]:
        with torch.no_grad():
            for x, _, _ in train_loader:
                x0 = x[0:1].to(device)
                break

            x_noisy = apply_noise(x0, noise_type, noise_ratio)
            z = model.encoder(x_noisy)
            z = z.view(-1, H, D)
            z = torch.tanh(z)

            traj = [z.reshape(-1).cpu().numpy()]  
            for _ in range(model.mh_update.hop_iter):
                z, _, _ = model.mh_update.hopfield(z, eval=znoise)
                traj.append(z.reshape(-1).cpu().numpy())

        traj = np.stack(traj, axis=0)       
        traj_umap = reducer.transform(traj)    

        # 4) Plot
        fig, ax = plt.subplots(figsize=(6,6))
        plt.rcParams.update({
            'font.size': 14,       
            'axes.titlesize': 16,   
            'axes.labelsize': 14,   
            'xtick.labelsize': 12,  
            'ytick.labelsize': 12, 
            'legend.fontsize': 12, 
        })
        ax.scatter(zs0_umap[:,0], zs0_umap[:,1],
                c='lightgray', s=5, alpha=0.3, label='Train latents')
        ax.plot(traj_umap[:,0], traj_umap[:,1], '-o',
                c='red', markersize=8, linewidth=2, label='Trajectory')
        ax.text(traj_umap[0,0], traj_umap[0,1], 'start',
                color='black', fontsize=12)
        ax.text(traj_umap[-1,0], traj_umap[-1,1], 'end',
                color='black', fontsize=12)

        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(loc='upper right')

        save_dir = os.path.join('figures', 'trajectory',
                                f"{args.dataset}_{args.model_name}")
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(
            save_dir,
            f"{name}_{noise_type}_{noise_ratio}_traj_{znoise}_umap.png"
        )
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        plt.close(fig)
        print(f"Saved UMAP trajectory plot to {out_path}")

    return reducer, zs0_umap
