import torch
import torch.nn as nn
import torch.nn.functional as F


class Hopfield(nn.Module):
    """One modern Hopfield update in latent space.

    z <- sum_i softmax(beta * sim(q, xi_i)) xi_i over a learnable codebook
    {xi_i}. During training, Gaussian noise of std `znoise` is added to the
    query before the update.
    """

    def __init__(self, args):
        super().__init__()
        self.num_pattern = args.num_pattern
        self.num_head = args.num_head
        self.emb_dim = args.latent_dim
        self.znoise = args.znoise
        self.beta = args.beta
        self.distance_metric = args.distance_metric
        self.codebook = nn.Parameter(self._init_codebook(), requires_grad=True)

    def _init_codebook(self):
        codebooks = []
        for _ in range(self.num_head):
            if self.distance_metric == 'euclidean':
                cb = torch.empty(self.num_pattern, self.emb_dim).uniform_(-0.8, 0.8)
            elif self.distance_metric == 'cos':
                cb = torch.empty(self.num_pattern, self.emb_dim).uniform_(-1, 1)
                cb = F.normalize(cb, p=2, dim=-1)
            else:
                raise ValueError(f"Unknown distance metric: {self.distance_metric}")
            codebooks.append(cb.unsqueeze(1))
        return torch.cat(codebooks, dim=1)  # [P, H, D]

    def forward(self, q, eval=False):
        # q: [B, H, D]
        if not eval:
            q = q + self.znoise * torch.randn_like(q)

        cb_exp = self.codebook.permute(1, 0, 2)  # [H, P, D]
        q_exp = q.permute(1, 0, 2)               # [H, B, D]

        if self.distance_metric == 'euclidean':
            q_norm2 = (q_exp ** 2).sum(dim=-1, keepdim=True)
            cb_norm2 = (cb_exp ** 2).sum(dim=-1).unsqueeze(1)
            dot = torch.einsum('hbd,hpd->hbp', q_exp, cb_exp)
            sim = -(q_norm2 + cb_norm2 - 2.0 * dot)
        else:  # cos
            q_norm = F.normalize(q_exp, p=2, dim=-1)
            cb_norm = F.normalize(cb_exp, p=2, dim=-1)
            sim = torch.einsum('hbd,hpd->hbp', q_norm, cb_norm)

        sim = sim.permute(1, 0, 2)                # [B, H, P]
        alpha = F.softmax(self.beta * sim, dim=-1)
        z = torch.einsum('bhp,hpd->bhd', alpha, cb_exp)
        return z, self.codebook, sim


class MH_update(nn.Module):
    """Latent refinement: tanh(encoder output), then `hop_iter` Hopfield updates.

    Returns the refined latent and a dict with
      'kl': sliced-Wasserstein distance between the projected similarity
            scores of the last update and a uniform distribution on [-1, 1]
            (used early in training against codebook collapse),
      'perplexity': perplexity of the argmax pattern usage in the batch.
    """

    def __init__(self, args):
        super().__init__()
        self.num_head = args.num_head
        self.code_dim = args.latent_dim
        self.beta = args.beta
        self.hop_iter = args.hop_iter
        self.hopfield = Hopfield(args)
        if not args.codebook_training:
            self.hopfield.codebook.requires_grad = False

    def wasserstein_loss(self, sim, num_projections=128):
        B, H, P = sim.shape
        losses = []
        for h in range(H):
            proj = F.normalize(torch.randn(num_projections, P, device=sim.device), dim=1)
            s_proj = torch.sort(sim[:, h, :] @ proj.T, dim=0)[0]
            target = torch.sort(torch.empty_like(s_proj).uniform_(-1, 1), dim=0)[0]
            losses.append(F.mse_loss(s_proj, target, reduction='sum'))
        return torch.stack(losses).mean()

    def compute_perplexity(self, sim):
        alpha = F.softmax(self.beta * sim, dim=-1)
        B, H, P = alpha.shape
        perplexities = []
        for h in range(H):
            counts = F.one_hot(alpha[:, h, :].argmax(dim=-1), num_classes=P).float().sum(dim=0)
            probs = counts / counts.sum()
            perplexities.append(torch.exp(-(probs * torch.log(probs + 1e-10)).sum()))
        return torch.stack(perplexities).mean()

    def forward(self, z_0, eval=False):
        z_0 = torch.tanh(z_0.view(-1, self.num_head, self.code_dim))

        zs = [z_0]
        sims = []
        for _ in range(self.hop_iter):
            z, _, sim = self.hopfield(zs[-1], eval)
            zs.append(z)
            sims.append(sim)

        kl_loss = self.wasserstein_loss(sims[-1])
        perplexity = self.compute_perplexity(sims[-1])

        z_out = zs[-1].reshape(-1, self.code_dim * self.num_head)
        return z_out, {'kl': kl_loss, 'perplexity': perplexity}
