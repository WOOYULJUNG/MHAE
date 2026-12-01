import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.mhae import MH_update

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1 / num_embeddings, 1 / num_embeddings)

    def forward(self, z):
        z_flat = z.view(-1, self.embedding_dim) 

        dist = torch.sum(z_flat ** 2, dim=1, keepdim=True) \
             - 2 * torch.matmul(z_flat, self.embedding.weight.T) \
             + torch.sum(self.embedding.weight.T ** 2, dim=0, keepdim=True)
        
        encoding_indices = torch.argmin(dist, dim=1)
        encodings = F.one_hot(encoding_indices, self.num_embeddings).type(z.dtype) 

        quantized = torch.matmul(encodings, self.embedding.weight) 
        quantized = quantized.view(z.shape)

        commitment_loss = F.mse_loss(quantized.detach(), z, reduction='sum')
        codebook_loss   = F.mse_loss(quantized, z.detach(), reduction='sum')
        loss = codebook_loss + self.commitment_cost * commitment_loss

        quantized = z + (quantized - z).detach()

        avg_probs = encodings.mean(dim=0) 
        entropy = -(avg_probs * torch.log(avg_probs + 1e-10)).sum()
        perplexity = torch.exp(entropy)

        return quantized, loss, perplexity

class CIFARConvEncoder(nn.Module):    
    def __init__(self, code_dim, feature_dim):
        super(CIFARConvEncoder, self).__init__()
        self.conv1 = nn.Conv2d(3, feature_dim, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(feature_dim)
        self.conv2 = nn.Conv2d(feature_dim, feature_dim*2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(feature_dim*2)
        self.conv3 = nn.Conv2d(feature_dim*2, feature_dim*4, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(feature_dim*4)
        self.linear = nn.Linear(feature_dim*4*4*4, code_dim)
        self.feature_dim = feature_dim

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.linear(x)
        return x
    
class CIFARConvDecoder(nn.Module):
    def __init__(self, code_dim, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim

        self.linear = nn.Linear(code_dim, feature_dim * 4 * 4 * 4)

        self.upsample1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv3 = nn.Conv2d(feature_dim * 4, feature_dim * 2, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(feature_dim * 2)

        self.upsample2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv2 = nn.Conv2d(feature_dim * 2, feature_dim, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(feature_dim)

        self.upsample3 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv1 = nn.Conv2d(feature_dim, 3, kernel_size=3, padding=1)

    def forward(self, z):
        x = self.linear(z)                           
        x = x.view(z.size(0), self.feature_dim * 4, 4, 4)

        x = self.upsample1(x)
        x = torch.relu(self.bn3(self.conv3(x)))       

        x = self.upsample2(x)
        x = torch.relu(self.bn2(self.conv2(x)))       

        x = self.upsample3(x)
        x = torch.tanh(self.conv1(x))               

        return x

class CIFARConvMHAE(nn.Module):
    def __init__(self, args):
        super().__init__()
        latent_dim = args.latent_dim * args.num_head
        print("latent_dim:", latent_dim)
        print("feature_dim:", args.feature_dim)
        self.encoder = CIFARConvEncoder(latent_dim, args.feature_dim)
        self.decoder = CIFARConvDecoder(latent_dim, args.feature_dim)
        self.mh_update = MH_update(args)


    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, eval=False):
        z = self.encode(x)
        z_refined, loss_dict = self.mh_update(z, eval)
        x_recon = self.decode(z_refined)
        return x_recon, z_refined, loss_dict

class CIFARConvAE(nn.Module):
    def __init__(self, feature_dim, code_dim):
        super().__init__()
        self.encoder = CIFARConvEncoder(code_dim, feature_dim)
        self.decoder = CIFARConvDecoder(code_dim, feature_dim)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z, None
    
class CIFARConvVAE(nn.Module):
    def __init__(self, feature_dim, code_dim):
        super().__init__()
        self.encoder = CIFARConvEncoder(code_dim * 2, feature_dim)
        self.decoder = CIFARConvDecoder(code_dim, feature_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std
    
    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def kl_loss(self, mu, logvar):
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return kl_div

    def forward(self, x, eval=False):
        h = self.encode(x)
        mu, logvar = torch.chunk(h, 2, dim=1)
        z = self.reparameterize(mu, logvar)
        if eval:
            z = mu
        x_recon = self.decode(z)
        kl_loss = self.kl_loss(mu, logvar)
        return x_recon, mu, {'kl': kl_loss}

class CIFARConvVQVAE(nn.Module):
    def __init__(self, feature_dim, code_dim, num_embeddings=128, commitment_cost=0.25):
        super().__init__()
        code_dim = code_dim * num_embeddings
        self.encoder = CIFARConvEncoder(code_dim, feature_dim)
        self.decoder = CIFARConvDecoder(code_dim, feature_dim)
        self.quantizer = VectorQuantizer(num_embeddings, code_dim, commitment_cost)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z_q):
        return self.decoder(z_q)

    def forward(self, x):
        z_e = self.encode(x)                      
        z_q, vq_loss, perplexity = self.quantizer(z_e)  
        x_recon = self.decode(z_q)                   
        return x_recon, z_q, {'align': vq_loss, 'perplexity': perplexity}


class MNISTConvEncoder(nn.Module):
    def __init__(self, code_dim, feature_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(1, feature_dim, 3, 2, 1)
        self.conv2 = nn.Conv2d(feature_dim, feature_dim * 2, 3, 2, 1)
        self.conv3 = nn.Conv2d(feature_dim * 2, feature_dim * 4, 3, 2, 1)
        self.linear = nn.Linear(feature_dim * 4 * 4 * 4, code_dim)

    def forward(self, x):
        x = torch.relu(self.conv1(x))       
        x = torch.relu(self.conv2(x))      
        x = torch.relu(self.conv3(x))       
        x = x.view(x.size(0), -1)
        return self.linear(x)

class MNISTConvDecoder(nn.Module):
    def __init__(self, code_dim, feature_dim):
        super().__init__()
        self.f = feature_dim

        self.fc = nn.Linear(code_dim, feature_dim * 4 * 4 * 4)

        self.upsample1 = nn.Upsample(size=7, mode='nearest')
        self.conv3 = nn.Conv2d(feature_dim * 4, feature_dim * 2, 3, padding=1)

        self.upsample2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv2 = nn.Conv2d(feature_dim * 2, feature_dim, 3, padding=1)

        self.upsample3 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv1 = nn.Conv2d(feature_dim, 1, 3, padding=1)

    def forward(self, z):
        x = self.fc(z)                              
        x = x.view(z.size(0), self.f * 4, 4, 4)      

        x = self.upsample1(x)                        
        x = torch.relu(self.conv3(x))               
        x = self.upsample2(x)                       
        x = torch.relu(self.conv2(x))                
        x = self.upsample3(x)                        
        x = torch.sigmoid(self.conv1(x))            

        return x

class MNISTConvAE(nn.Module):
    def __init__(self, feature_dim, code_dim):
        super().__init__()
        self.encoder = MNISTConvEncoder(code_dim, feature_dim)
        self.decoder = MNISTConvDecoder(code_dim, feature_dim)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z, None

class MNISTConvVAE(nn.Module):
    def __init__(self, feature_dim, code_dim):
        super().__init__()
        self.encoder = MNISTConvEncoder(code_dim * 2, feature_dim)
        self.decoder = MNISTConvDecoder(code_dim, feature_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std
    
    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def kl_loss(self, mu, logvar):
        kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return kl_div
    
    def forward(self, x, eval=False):
        h = self.encode(x)
        mu, logvar = torch.chunk(h, 2, dim=1)
        z = self.reparameterize(mu, logvar)
        if eval:
            z = mu
        x_recon = self.decode(z)
        kl_loss = self.kl_loss(mu, logvar)
        return x_recon, mu, {'kl': kl_loss}

class MNISTConvVQVAE(nn.Module):
    def __init__(self, feature_dim, code_dim, num_embeddings=128, commitment_cost=0.25):
        super().__init__()
        code_dim = code_dim * num_embeddings
        self.encoder = MNISTConvEncoder(code_dim, feature_dim)
        self.decoder = MNISTConvDecoder(code_dim, feature_dim)
        self.quantizer = VectorQuantizer(num_embeddings, code_dim, commitment_cost)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z_q):
        return self.decoder(z_q)

    def forward(self, x):
        z_e = self.encode(x)                      
        z_q, vq_loss, perplexity = self.quantizer(z_e)  
        x_recon = self.decode(z_q)                
        return x_recon, z_q, {'align': vq_loss, 'perplexity': perplexity}

class MNISTConvMHAE(nn.Module):
    def __init__(self, args):
        super().__init__()
        latent_dim = args.latent_dim * args.num_head
        print("latent_dim:", latent_dim)
        print("feature_dim:", args.feature_dim)
        self.encoder = MNISTConvEncoder(latent_dim, args.feature_dim)
        self.decoder = MNISTConvDecoder(latent_dim, args.feature_dim)
        self.mh_update = MH_update(args)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, eval=False):
        z = self.encode(x)
        z_refined, loss_dict = self.mh_update(z, eval)
        x_recon = self.decode(z_refined)
        return x_recon, z_refined, loss_dict
    