import torch
from torch import nn, optim
import argparse
from utils import *

def get_args():
    parser = argparse.ArgumentParser(description="Training configuration for MHAE and baselines.")

    # General arguments
    parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducibility.')
    parser.add_argument('--batch_size', type=int, default=100, help='Batch size for training.')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs.')
    parser.add_argument('--device', type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help='Device to use (cuda or cpu).')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate for optimizer.')
    parser.add_argument('--csv_name', type=str, default='test', help='CSV file name for saving metrics.')
    parser.add_argument('--train_again', action=argparse.BooleanOptionalAction, default=False, help='Whether to train the model again.')
    parser.add_argument('--v_pca', action=argparse.BooleanOptionalAction, default=False, help='Whether to run PCA visualization.')
    parser.add_argument('--v_tsne', action=argparse.BooleanOptionalAction, default=False, help='Whether to run t-SNE visualization.')
    parser.add_argument('--v_umap', action=argparse.BooleanOptionalAction, default=False, help='Whether to run UMAP visualization.')
    parser.add_argument('--v_energy', action=argparse.BooleanOptionalAction, default=False, help='Whether to run energy visualization.')
    parser.add_argument('--v_iteration', action=argparse.BooleanOptionalAction, default=False, help='Whether to visualize Hopfield iterations.')

    # Dataset and augmentation arguments
    parser.add_argument('--dataset', type=str, default='mnist', 
                        choices=['cifar10', 'mnist'],
                        help='Dataset to use.')
    parser.add_argument('--augment', type=str, default='None',
                        choices=['RandomGaussianNoise', 'RandomShift', 'AddGaussianNoise', 'PatchMasking', 'None', 'All', 'RandomShiftAddGaussianNoise'],
                        help='Data augmentation strategy.')
    parser.add_argument('--augment_ratio', type=float, default=0.25, help='Ratio for data augmentation.')
    parser.add_argument('--model_name', type=str, default='MHAE',
                        choices=['MHAE', 'AE', 'VAE', 'VQVAE', 'DAE'],
                        help='Model architecture.')
    parser.add_argument('--feature_dim', type=int, default=32, help='Feature dimension for encoder/decoder.')

    # MHAE specific arguments
    parser.add_argument('--num_pattern', type=int, default=1024, help='Number of codebook patterns.')
    parser.add_argument('--num_head', type=int, default=1, help='Number of heads.')
    parser.add_argument('--latent_dim', type=int, default=32, help='Latent dimension per head.')
    parser.add_argument('--znoise', type=float, default=0.05, help='noise std in latent z.')
    parser.add_argument('--codebook_training', action=argparse.BooleanOptionalAction, default=True, help='Whether to train codebook.')
    parser.add_argument('--distance_metric', type=str, default='cos',
                        choices=['euclidean', 'cos'], help='Similarity used in the Hopfield update.')
    parser.add_argument('--beta', type=float, default=10.0, help='Beta value for Hopfield update.')
    parser.add_argument('--hop_iter', type=int, default=10, help='Number of Hopfield iterations.')

    parser.add_argument('--kl_cost', type=float, default=0.001, help='Weight of the KL term (VAE) or the sliced-Wasserstein term (MHAE).')
    parser.add_argument('--al_cost', type=float, default=0.0, help='Align loss weight.')
    parser.add_argument('--div_cost', type=float, default=0.0, help='Diversity loss weight.')
    parser.add_argument('--decay_step', type=int, default=0, help='Epoch after which the auxiliary loss terms are switched off.')

    # Linear Probe arguments
    parser.add_argument('--linear_eval', action=argparse.BooleanOptionalAction,
                        default=True, help='Run downstream linear probe.')
    parser.add_argument('--linear_epochs', type=int, default=100,
                        help='Epochs for training linear classifier.')
    parser.add_argument('--linear_lr', type=float, default=1e-3,
                        help='Learning rate for linear classifier.')

    args = parser.parse_args()
    if args.model_name == 'MHAE':
        if args.kl_cost == 0.001:
            args.kl_cost = 1.0
        if args.decay_step == 0:
            args.decay_step = 50
    elif args.model_name == 'VQVAE':
        args.al_cost = 1.0
    elif args.model_name == 'VAE':
        args.kl_cost = 1.0

    if args.dataset == 'mnist':
        args.latent_dim = 32
    elif args.dataset == 'cifar10':
        args.latent_dim = 32

    if args.model_name == 'DAE':
        args.augment = 'AddGaussianNoise'

    return args

def train(args, train_loader, model, epoch, optimizer, loss_function):
    model.train()

    train_loss = 0
    for batch_idx, (img_x, img_y, _) in enumerate(train_loader):
        img_x = img_x.to(args.device)
        img_y = img_y.to(args.device)

        total_length = len(train_loader.dataset)
        optimizer.zero_grad()

        recon_batch, _, loss_dict = model(img_x)

        loss = get_loss(args, recon_batch, img_y, loss_dict, batch_idx, epoch, loss_function, total_length)

        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)/ args.batch_size
    print(f'====> Epoch: {epoch} Average loss: {train_loss:.4f}')
    return model

def test(args, test_loader, model, loss_function):
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for i, (data, _, _) in enumerate(test_loader):
            data = data.to(args.device)
            if args.model_name in ['VAE', 'MHAE']:
                recon_batch, _, loss_dict = model(data, eval=True)
            else:
                recon_batch, _, loss_dict = model(data)
            loss = loss_function(recon_batch, data).item() 
            loss = loss/ args.batch_size
            test_loss += loss

    test_loss /= len(test_loader)/ args.batch_size
    print(f'====> Test set loss: {test_loss:.4f}')
    
def eval(args, name, test_loader, model, noise_type, noise_ratio=0.05):
    model.eval()
    model.to(args.device)
    reconstructions, originals = [], []
    noisy_reconstructions, noisy_originals = [], []
    with torch.no_grad():
        for i, (data, _, _) in enumerate(test_loader):
            data = data.to(args.device)
            if args.model_name in ['VAE', 'MHAE']:
                recon, _, _ = model(data, eval=True)
            else:
                recon, _, _ = model(data)
            
            reconstructions.append(recon)
            originals.append(data)

            data_noisy = apply_noise(data, noise_type=noise_type, noise_std=noise_ratio,
                                     mask_ratio=noise_ratio)
            if args.model_name in ['VAE', 'MHAE']:
                recon_noisy, _, _ = model(data_noisy, eval=True)
            else:
                recon_noisy, _, _ = model(data_noisy)
            noisy_reconstructions.append(recon_noisy)
            noisy_originals.append(data_noisy)

    metrics = get_figure_reconstructions_all(args, name, noise_type, noise_ratio, reconstructions, originals, noisy_reconstructions, noisy_originals)

    return metrics

def train_linear_probe(args, model, train_loader):
    if args.model_name == 'MHN':
        print("Linear probe not supported for MHN model.")
        return None
    model.eval()
    z_train, label_train = extract_latent_features(args, model, train_loader, args.device, noise_type=None, noise_ratio=0.0)
    label_len = int(label_train.max()) + 1
    print(f"Number of classes: {label_len}")
    clf = nn.Linear(z_train.shape[1], label_len).to(args.device)
    opt = optim.Adam(clf.parameters(), lr=args.linear_lr)

    clf.train()
    for epochs in range(args.linear_epochs):
        for idx in range(0, len(z_train), args.batch_size):
            z_batch  = z_train[idx:idx+args.batch_size]
            label_batch  = label_train[idx:idx+args.batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(clf(z_batch), label_batch)
            loss.backward()
            opt.step()
        if epochs % 10 == 0:
            print(f"Linear Probe Epoch {epochs}/{args.linear_epochs}, Loss: {loss.item():.4f}")
    return clf

def eval_linear_probe(args, test_loader, model, clf, noise_type, noise_ratio=0.05):
    if args.model_name == 'MHN':
        return 0.0
    clf.eval()
    model.eval()
    z_test, label_test = extract_latent_features(args, model, test_loader, args.device, noise_type, noise_ratio)
    y_pred = clf(z_test).argmax(dim=1)

    acc = (y_pred == label_test).float().mean().item()
    print(f'Linear Probe Accuracy on {noise_type} with ratio {noise_ratio}: {acc:.4f}')
    return acc

if __name__ == "__main__":
    args = get_args()
    print(args)
    set_seed(args.seed)
    train_loader, test_loader = get_data(args.dataset, args.batch_size, args.augment, args.augment_ratio)
    model = get_model(args)

    if args.model_name == 'MHAE':
        name = f'L{args.latent_dim}_H{args.num_head}_P{args.num_pattern}_B{args.beta}_I{args.hop_iter}_zn{args.znoise}_r{args.augment_ratio}_e{args.epochs}_kl{args.kl_cost}_seed{args.seed}'
    elif args.model_name == 'VQVAE':
        name = f'L{args.latent_dim}_H{args.num_head}_P{args.num_pattern}_e{args.epochs}_seed{args.seed}'
    elif args.model_name in ['VAE', 'AE']:
        name = f'L{args.latent_dim}_H{args.num_head}_e{args.epochs}_seed{args.seed}'
    elif args.model_name == 'DAE':
        name = f'L{args.latent_dim}_H{args.num_head}_r{args.augment_ratio}_e{args.epochs}_seed{args.seed}'
    else:
        name = f'e{args.epochs}_seed{args.seed}'

    save_model_dir = f'pt/{args.dataset}_{args.model_name}'
    os.makedirs(save_model_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_model_dir, f'{name}_final.pth')
    print(f"Checkpoint path: {checkpoint_path}")
    if os.path.isfile(checkpoint_path) and not args.train_again:
        state = torch.load(checkpoint_path, map_location=args.device)
        print(f"Loading checkpoint from {checkpoint_path}")
        model.load_state_dict(state)
        print("Checkpoint detected, skipping training. Latent Visualization only.")
    else:
        print("No checkpoint found, starting training from scratch.")
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        if args.dataset in ['mnist', 'fashionmnist']:
            loss_function = nn.BCELoss(reduction='sum')
            if args.model_name in ['MHN']:
                loss_function = nn.MSELoss(reduction='sum')
        elif args.dataset in ['cifar10']:
            loss_function = nn.MSELoss(reduction='sum')
                
        print(f"\n==== {args.model_name}: training ====")
        for epoch in range(1, args.epochs + 1):
            model = train(args, train_loader, model, epoch, optimizer, loss_function)
            test(args, test_loader, model, loss_function)

        print(f"\n==== {args.model_name}: linear probe ====")
        clf = train_linear_probe(args, model, train_loader)

        print(f"\n==== {args.model_name}: evaluation ====")
        for noise_type, ratio in [('none', 0.0),
                                ('gaussian', 0.1), ('gaussian', 0.3), ('gaussian', 0.5), ('gaussian', 1.0), 
                                ('mask', 0.3), ('mask', 0.5), ('mask', 0.7),
                                ('saltpepper', 0.1), ('saltpepper', 0.3), ('saltpepper', 0.5),
                                ('block', 0.4), ('block', 0.5), ('block', 0.6), ('block', 0.7)]:
            metrics = eval(args, name, test_loader, model, noise_type, noise_ratio=ratio)
            acc = eval_linear_probe(args, test_loader, model, clf, noise_type, noise_ratio=ratio)
            save_metrics_to_csv(args.dataset, args.model_name, args.csv_name, name, metrics, acc, noise_type, noise_ratio=ratio)

        torch.save(model.state_dict(), checkpoint_path)
        print(f"Model saved to {checkpoint_path}")

    if args.v_pca:
        print(f"\n==== {args.model_name}: PCA visualization ====")
        get_figure_latent(args, name, model, train_loader)
    if args.v_tsne:
        print(f"\n==== {args.model_name}: t-SNE visualization ====")
        get_figure_tsne(args, name, model, train_loader)
    if args.v_umap:
        print(f"\n==== {args.model_name}: UMAP visualization ====")
        get_figure_umap(args, name, model, train_loader)
    if args.v_energy:
        print(f"\n==== {args.model_name}: Energy visualization ====")
        get_figure_energy(args, name, model, train_loader)
    if args.v_iteration:
        print(f"\n==== {args.model_name}: Hopfield Iteration visualization ====")
        reducer, zs0_umap = None, None
        for noise_type, ratio in [('none', 0.0),
                                ('gaussian', 0.1), ('gaussian', 0.3), ('gaussian', 0.5), ('gaussian', 1.0), 
                                ('mask', 0.3), ('mask', 0.5), ('mask', 0.7),
                                ('saltpepper', 0.1), ('saltpepper', 0.3), ('saltpepper', 0.5),
                                ('block', 0.4), ('block', 0.5), ('block', 0.6), ('block', 0.7)]:
            reducer, zs0_umap = get_figure_query_trajectory(reducer, zs0_umap, args, name, model, train_loader, noise_type, noise_ratio=ratio)