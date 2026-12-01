import random

import torch
import torchvision
import torchvision.transforms as transforms


class AddGaussianNoise:
    def __init__(self, mean=0., std=0.1):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        return tensor + torch.randn_like(tensor) * self.std + self.mean


class RandomGaussianNoise:
    def __init__(self, mean=0.):
        self.mean = mean

    def __call__(self, tensor):
        std = random.uniform(0.3, 1.0)
        return tensor + torch.randn_like(tensor) * std + self.mean


class RandomShift:
    def __init__(self, max_shift=2):
        self.max_shift = max_shift

    def __call__(self, img):
        shift_x = random.randint(-self.max_shift, self.max_shift)
        shift_y = random.randint(-self.max_shift, self.max_shift)
        return transforms.functional.affine(img, angle=0, translate=(shift_x, shift_y), scale=1.0, shear=0)


class PatchMasking:
    """Zero out a random subset of patches on a num_patches x num_patches grid."""

    def __init__(self, num_patches=4, mask_ratio=0.25):
        self.num_patches = num_patches
        self.mask_ratio = mask_ratio

    def __call__(self, tensor):
        c, h, w = tensor.shape
        patch_h = h // self.num_patches
        patch_w = w // self.num_patches

        total_patches = self.num_patches ** 2
        num_mask = int(self.mask_ratio * total_patches)
        mask_indices = random.sample(range(total_patches), num_mask)

        tensor = tensor.clone()
        for idx in mask_indices:
            i = idx // self.num_patches
            j = idx % self.num_patches
            y_start = i * patch_h
            x_start = j * patch_w
            tensor[:, y_start:y_start + patch_h, x_start:x_start + patch_w] = 0.

        return tensor


def _augmentation(augment, mask_ratio, noise_std):
    if augment == 'PatchMasking':
        return PatchMasking(num_patches=4, mask_ratio=mask_ratio)
    if augment == 'AddGaussianNoise':
        return AddGaussianNoise(mean=0.0, std=noise_std)
    if augment == 'RandomShift':
        return RandomShift(max_shift=2)
    if augment == 'RandomGaussianNoise':
        return RandomGaussianNoise(mean=0.0)
    if augment == 'All':
        return transforms.Compose([
            RandomGaussianNoise(mean=0.0),
            RandomShift(max_shift=2),
            PatchMasking(num_patches=4, mask_ratio=0.25),
        ])
    if augment == 'RandomShiftAddGaussianNoise':
        return transforms.Compose([
            RandomShift(max_shift=2),
            AddGaussianNoise(mean=0.0, std=noise_std),
        ])
    return None


class CIFARDataset:
    """CIFAR-10 scaled to [-1, 1]. Returns (input, clean target, label).

    With an augmentation, half of the training inputs are corrupted and the
    target stays clean (denoising objective).
    """

    def __init__(self, dataroot='data', isTrain=False, download=True, augment='None', augment_ratio=0.25):
        self.dataset = torchvision.datasets.CIFAR10(
            root=dataroot,
            train=isTrain,
            download=download,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]))
        self.transform = _augmentation(augment, mask_ratio=0.25, noise_std=0.5)
        if self.transform is not None:
            print('Using augmentation:', augment)

    def __getitem__(self, index):
        img, label = self.dataset[index]
        if self.transform is not None and random.random() < 0.5:
            img_x = self.transform(img)
        else:
            img_x = img.clone()
        return img_x, img.clone(), label

    def __len__(self):
        return len(self.dataset)


class MNISTDataset:
    """MNIST in [0, 1]. Returns (input, clean target, label).

    With an augmentation, every training input is corrupted and the target
    stays clean (denoising objective).
    """

    def __init__(self, dataroot='data', isTrain=False, download=True, augment='None', augment_ratio=0.25):
        self.dataset = torchvision.datasets.MNIST(
            root=dataroot,
            train=isTrain,
            download=download,
            transform=transforms.ToTensor(),
        )
        self.transform = _augmentation(augment, mask_ratio=augment_ratio, noise_std=augment_ratio)
        if self.transform is not None:
            print('Using augmentation:', augment)

    def __getitem__(self, index):
        img, label = self.dataset[index]
        img_x = self.transform(img) if self.transform is not None else img.clone()
        return img_x, img.clone(), label

    def __len__(self):
        return len(self.dataset)
