"""Associative recall of a small set of stored images.

Trains MHAE, a pixel-space modern Hopfield network (MHN) or a plain
autoencoder (AE) on the first `n_samples` training images, then asks each
model to restore those images from random pixel dropout ("Random") and from
masking the bottom part of the image ("Mask"). An image counts as recalled
when the per-pixel MSE to the original is below `mse_threshold`.
"""
import argparse
import csv
import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Subset

from model.models import MNISTConvAE, CIFARConvAE, MNISTConvMHAE, CIFARConvMHAE

parser = argparse.ArgumentParser(description='Associative recall with MHAE, MHN and AE')

# Dataset & Seed
parser.add_argument('--dataset', type=str, default='MNIST', choices=['MNIST', 'CIFAR10'], help='Dataset name.')
parser.add_argument('--model_name', type=str, default='MHAE', choices=['MHAE', 'MHN', 'AE'], help='Model name.')
parser.add_argument('--csv_name', type=str, default='0731', help='CSV file name for results.')
parser.add_argument('--seed', type=int, default=42, help='Random seed.')

# Training
parser.add_argument('--n_samples', type=int, default=100, help='Number of samples.')
parser.add_argument('--epochs', type=int, default=5000, help='Number of epochs.')
parser.add_argument('--batch_size', type=int, default=100, help='Batch size.')
parser.add_argument('--decay_step', type=int, default=50000, help='Epoch after which the sliced-Wasserstein term is switched off.')

# Learning rates
parser.add_argument('--lr_mh', type=float, default=1e-2, help='Learning rate for MHN.')
parser.add_argument('--lr_mhae', type=float, default=1e-4, help='Learning rate for MHAE.')
parser.add_argument('--lr_ae', type=float, default=1e-4, help='Learning rate for AE.')

# Hyperparameters
parser.add_argument('--beta_mh', type=float, default=1e6, help='Beta for MHN.')
parser.add_argument('--p_noise', type=float, default=0.3, help='Noise probability.')
parser.add_argument('--mse_threshold', type=float, default=0.01, help='MSE threshold.')

# Latent & Codebook
parser.add_argument('--latent_dim', type=int, default=32, help='Latent dimension.')
parser.add_argument('--num_pattern', type=int, default=1024, help='Number of num_pattern (codebook size).')
parser.add_argument('--znoise', type=float, default=0.05, help='Noise std in latent z.')
parser.add_argument('--beta_mhae', type=float, default=10.0, help='Beta for MHAE.')
parser.add_argument('--hop_iter', type=int, default=5, help='Number of Hopfield iterations.')
parser.add_argument('--distance_metric', type=str, default='cos', choices=['euclidean', 'cos'], help='Similarity used in the Hopfield update.')
parser.add_argument('--codebook_training', action=argparse.BooleanOptionalAction, default=True, help='Whether to train codebook.')
parser.add_argument('--kl_cost', type=float, default=1.0, help='Weight of the sliced-Wasserstein term.')

# Encoder/Decoder
parser.add_argument('--feature_dim', type=int, default=32, help='Feature dimension for encoder/decoder.')
parser.add_argument('--num_head', type=int, default=1, help='Number of heads.')

args = parser.parse_args()

seed = args.seed
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

if args.model_name == 'MHAE':
    args.beta = args.beta_mhae

if args.epochs == 5000:
    args.MHN_epochs = args.MHAE_epochs = args.AE_epochs = min(5_000_000 // args.n_samples, 100_000)
else:
    args.MHN_epochs = args.MHAE_epochs = args.AE_epochs = args.epochs


args.batch_size = min(100, args.n_samples)

print(args)

class MNISTModernHopfieldNetwork(nn.Module):
    def __init__(self, num_patterns=128, dim=784, beta=2.0):
        super().__init__()
        self.beta = beta
        self.memory = nn.Parameter(torch.randn(num_patterns, dim))

    def forward(self, x):
        attn = torch.softmax(self.beta * x @ self.memory.T, dim=-1)  # [B, P]
        z    = attn @ self.memory  
        
        hard_attn = F.one_hot(attn.argmax(dim=-1), num_classes=attn.size(1)).float()
        mean_attn = hard_attn.mean(dim=0)
        entropy = -(mean_attn * (mean_attn + 1e-10).log()).sum()
        perplexity = torch.exp(entropy)
        return torch.sigmoid(z), perplexity

class CIFARModernHopfieldNetwork(nn.Module):
    def __init__(self, num_patterns=128, dim=3072, beta=2.0):
        super().__init__()
        self.beta = beta
        self.memory = nn.Parameter(torch.randn(num_patterns, dim))

    def forward(self, x):
        # x: [B, D], binary {0,1}
        attn = torch.softmax(self.beta * x @ self.memory.T, dim=-1)  # [B, P]
        z    = attn @ self.memory  
        
        hard_attn = F.one_hot(attn.argmax(dim=-1), num_classes=attn.size(1)).float()
        mean_attn = hard_attn.mean(dim=0)
        entropy = -(mean_attn * (mean_attn + 1e-10).log()).sum()
        perplexity = torch.exp(entropy)
        return torch.tanh(z), perplexity

if args.dataset == 'CIFAR10':
    transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
elif args.dataset == 'MNIST':
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    trainset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
indices       = list(range(len(trainset)))
train_subset  = Subset(trainset, indices[:args.n_samples])
trainloader   = torch.utils.data.DataLoader(
    train_subset, batch_size=args.batch_size, shuffle=True
)
device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(model, model_name, trainloader, optimizer, criterion, epochs):
    for epoch in range(epochs):
        total_loss = 0.0
        model.train()
        for imgs, _ in trainloader:
            imgs = imgs.to(device) 
            optimizer.zero_grad()
            if model_name == 'MHN':
                imgs = imgs.view(imgs.size(0), -1)
                rec, perplexity = model(imgs)
                recon_loss = criterion(rec, imgs)
                loss = recon_loss
            elif model_name == 'MHAE':
                rec, _, loss_dict = model(imgs)
                if epoch <= args.decay_step:
                    recon_loss = criterion(rec, imgs)
                    loss = recon_loss + args.kl_cost * loss_dict['kl']
                else:
                    recon_loss = criterion(rec, imgs)
                    loss = recon_loss
                perplexity = loss_dict['perplexity']
            elif model_name == 'AE':
                rec, _, _ = model(imgs)
                recon_loss = criterion(rec, imgs)
                loss = recon_loss
                perplexity = None
            loss.backward()
            optimizer.step()
            total_loss += recon_loss.item()
        if epoch % max(1, epochs // 10) == 0:
            if epoch <= args.decay_step and model_name == 'MHAE':
                print(f"Epoch {epoch:4d}/{epochs} | Loss: {total_loss/len(trainloader):.4f} | KL Loss: {args.kl_cost * loss_dict['kl']:.4f} | Perplexity: {perplexity:.4f}")
            elif perplexity is not None:
                print(f"Epoch {epoch:4d}/{epochs} | Loss: {total_loss/len(trainloader):.4f} | Perplexity: {perplexity:.4f}")
            else:
                print(f"Epoch {epoch:4d}/{epochs} | Loss: {total_loss/len(trainloader):.4f}")
    return model

if args.model_name == 'AE':
    if args.dataset == 'CIFAR10':
        model_ae = CIFARConvAE(feature_dim=32, code_dim=args.latent_dim).to(device)
        criterion_ae = nn.MSELoss(reduction='sum')
    elif args.dataset == 'MNIST':
        model_ae = MNISTConvAE(feature_dim=32, code_dim=args.latent_dim).to(device)
        criterion_ae = nn.BCELoss(reduction='sum')
    optimizer_ae = optim.Adam(model_ae.parameters(), lr=args.lr_ae)
    model_name = 'AE'
    print(f"Training AE")
    model_ae = train(model_ae, model_name, trainloader, optimizer_ae, criterion_ae, epochs=args.AE_epochs)

if args.model_name == 'MHAE':
    if args.dataset == 'CIFAR10':
        model_mhae = CIFARConvMHAE(args=args).to(device)    
        criterion_mhae = nn.MSELoss(reduction='sum')
    elif args.dataset == 'MNIST':
        model_mhae = MNISTConvMHAE(args=args).to(device)
        criterion_mhae = nn.BCELoss(reduction='sum')
    optimizer_mhae = optim.Adam(model_mhae.parameters(), lr=args.lr_mhae)
    model_name = 'MHAE'

    print(f"Training MHAE")
    model_mhae = train(model_mhae, model_name, trainloader, optimizer_mhae, criterion_mhae, epochs=args.MHAE_epochs)

if args.model_name == 'MHN':
    if args.dataset == 'CIFAR10':
        model_mh  = CIFARModernHopfieldNetwork(num_patterns=args.num_pattern, dim=32*32*3, beta=args.beta_mh).to(device)
        criterion_mh = nn.MSELoss(reduction='sum')
    elif args.dataset == 'MNIST':
        model_mh  = MNISTModernHopfieldNetwork(num_patterns=args.num_pattern, dim=28*28, beta=args.beta_mh).to(device)
        criterion_mh = nn.BCELoss(reduction='sum')
    optimizer_mh = optim.Adam(model_mh.parameters(), lr=args.lr_mh)
    model_name = 'MHN'
    print(f"Training MHN")
    model_mh = train(model_mh, model_name, trainloader, optimizer_mh, criterion_mh, epochs=args.MHN_epochs)

all_imgs = torch.stack([train_subset[i][0] for i in range(len(train_subset))])  
all_flat = all_imgs.view(args.n_samples, -1).to(device)

# Evaluation
test_flat = all_flat

def apply_noise(x, p=0.3):
    mask = (torch.rand_like(x) > p).float() 
    return x * mask

def apply_mask(x, p=0.3):
    x_img = x.clone()
    x_img[:, :, int(x_img.size(2)*(1-p)):, :] = 0
    return x_img

save_dir_csv = os.path.join('figures/table', args.csv_name)
os.makedirs(save_dir_csv, exist_ok=True)
save_dir_figure = os.path.join(f'figures/MHN_{args.dataset}', args.csv_name)
os.makedirs(save_dir_figure, exist_ok=True)
if args.model_name == 'MHAE':
    name = f"{args.model_name}_p{args.num_pattern}_I{args.hop_iter}_z{args.znoise}_b{args.beta}_e{args.epochs}_seed{args.seed}"
elif args.model_name == 'MHN':
    name = f"{args.model_name}_p{args.num_pattern}_e{args.epochs}"
else:
    name = f"{args.model_name}_e{args.epochs}"

def evaluate_model(model_name, noisy_input, test_flat, args, noise):
    mse_values = None
    rec_noisy = None

    if model_name == 'MHAE':
        model_mhae.eval()
        with torch.no_grad():
            if args.dataset == 'CIFAR10':
                noisy_input = noisy_input.view(noisy_input.size(0), 3, 32, 32)
            elif args.dataset == 'MNIST':
                noisy_input = noisy_input.view(noisy_input.size(0), 1, 28, 28)
            noisy_input = noisy_input.to(device)
            rec_noisy, _, _ = model_mhae(noisy_input, eval=True)
            rec_noisy = rec_noisy.view(rec_noisy.size(0), -1)

    elif model_name == 'MHN':
        model_mh.eval()
        with torch.no_grad():
            noisy_input = noisy_input.view(noisy_input.size(0), -1)
            noisy_input = noisy_input.to(device)
            rec_noisy, _ = model_mh(noisy_input)

    elif model_name == 'AE':
        model_ae.eval()
        with torch.no_grad():
            if args.dataset == 'CIFAR10':
                noisy_input = noisy_input.view(noisy_input.size(0), 3, 32, 32)
            elif args.dataset == 'MNIST':
                noisy_input = noisy_input.view(noisy_input.size(0), 1, 28, 28)
            noisy_input = noisy_input.to(device)
            rec_noisy, _, _ = model_ae(noisy_input)
            rec_noisy = rec_noisy.view(rec_noisy.size(0), -1)

    mse_values = ((rec_noisy - test_flat) ** 2).mean(dim=1) 
    mse_mean = mse_values.mean().item()
    correct_count = (mse_values < args.mse_threshold).sum().item()

    print(f"MSE {model_name}: {mse_mean:.4f}")
    print(f"{model_name} (noisy in): {correct_count}/{test_flat.size(0)} correct (MSE < {args.mse_threshold})")

    row = {
        'Dataset': args.dataset,
        'Model': model_name,
        'Experiment': name,
        'Noise': noise,
        'p_noise': args.p_noise,
        'MSE': mse_mean,
        'Correct Count': correct_count,
        'Total Count': test_flat.size(0),
        'Accuracy': correct_count / test_flat.size(0),
    }
    csv_path = os.path.join(save_dir_csv, f"results.csv")
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, mode="a", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    print(f"Saved MSE values to {csv_path}")

    return rec_noisy, noisy_input


def show_image(tensor, title=""):
    if args.dataset == 'CIFAR10':
        tensor = tensor.view(3, 32, 32)
        denorm = lambda x: x * 0.5 + 0.5
        tensor = denorm(tensor)
        plt.imshow(tensor.cpu().numpy().transpose(1, 2, 0))
    elif args.dataset == 'MNIST':
        tensor = tensor.view(28, 28)
        plt.imshow(tensor.cpu().numpy(), cmap='gray')
    plt.title(title)
    plt.axis('off')


def visualize_results(model_name, noisy_input, rec_noisy, test_flat, args, noise):
    show_n = min(args.n_samples, 10)
    plt.figure(figsize=(10, show_n * 2))

    for i in range(show_n):
        plt.subplot(show_n, 3, 3 * i + 1)
        show_image(test_flat[i], "Original")

        plt.subplot(show_n, 3, 3 * i + 2)
        show_image(noisy_input[i], f"Input ({noise}), p={args.p_noise}")

        plt.subplot(show_n, 3, 3 * i + 3)
        show_image(rec_noisy[i], f"{model_name} Recall")

    plt.tight_layout()
    fig_path = os.path.join(save_dir_figure, f"recall_results_{name}_{args.n_samples}_{noise}_{args.p_noise}.png")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved figure to {fig_path}")

for noise in ['None', 'Random', 'Mask']:
    print(f"Evaluating with noise: {noise}, p={args.p_noise}")
    if noise == 'None':
        noisy_input = test_flat  
    elif noise == 'Random':
        noisy_input = apply_noise(test_flat, p=args.p_noise)
    elif noise == 'Mask':
        if args.dataset == 'CIFAR10':
            noisy_input = test_flat.view(test_flat.size(0), 3, 32, 32)
        elif args.dataset == 'MNIST':
            noisy_input = test_flat.view(test_flat.size(0), 1, 28, 28)
        noisy_input = apply_mask(noisy_input, p=args.p_noise)
        noisy_input = noisy_input.view(noisy_input.size(0), -1)

    rec_noisy, noisy_input = evaluate_model(args.model_name, noisy_input, test_flat, args, noise)
    visualize_results(args.model_name, noisy_input, rec_noisy, test_flat, args, noise)