import math
import torch
import torch.nn as nn
import numpy as np

from .noise_networks import create_noise_network


def make_beta_schedule(schedule="linear", n_timesteps=1000, start=1e-4, end=2e-2):
    """
    Create beta schedule.
    :param schedule: "linear" or "cosine"
    :param n_timesteps: number of timesteps
    :param start: starting beta
    :param end: ending beta
    """
    if schedule == "linear":
        betas = torch.linspace(start, end, n_timesteps)
    elif schedule == "cosine":
        timesteps = torch.arange(n_timesteps + 1, dtype=torch.float64) / n_timesteps
        alphas_cumprod = torch.cos((timesteps + 0.008) / 1.016 * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        betas = torch.clamp(betas, 0, 0.999)
    else:
        raise ValueError(f"Unknown beta schedule: {schedule}")
    
    return betas


def extract_into_tensor(a, t, x_shape):
    """
    Extract values from a schedule and reshape to x.
    """
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def noise_like(shape, device, dtype=None, repeat=False):
    """
    Create noise tensor with the given shape.
    """
    repeat_noise = lambda: torch.randn((1, *shape[1:]), device=device, dtype=dtype).repeat(shape[0], *((1,) * (len(shape) - 1)))
    noise = lambda: torch.randn(shape, device=device, dtype=dtype)
    return repeat_noise() if repeat else noise()


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]





class TimestepEmbedding(nn.Module):
    """
    Timestep embedding for DDPM time conditioning.
    """
    def __init__(self, embedding_dim, time_embed_dim):
        super().__init__()
        
        self.time_embed = nn.Sequential(
            nn.Linear(embedding_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

    def forward(self, t):
        """
        :param t: timestep tensor [B]
        :return: timestep embedding [B, time_embed_dim]
        """
        half_dim = self.time_embed[0].in_features // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        
        return self.time_embed(emb)



class DiADConditionalDDPMModel(nn.Module):
    """
    DiAD-style Conditional DDPM model for anomaly detection.
    Uses DiAD's AutoencoderKL1D and UNet architecture with DDPM dynamics.
    """
    
    def __init__(self, config):
        super(DiADConditionalDDPMModel, self).__init__()
        self.config = config
        self.n_features = getattr(config, 'latent_c_in', config.c_in)
        self.d_model = getattr(config, 'latent_d_model', self.n_features)
        self.seq_len = getattr(config, 'latent_seq_len', config.seq_len)
        self.timesteps = config.timesteps
        self.parameterization = "eps"

        self.autoencoder = None
        
        self.register_schedule(
            given_betas=None,
            beta_schedule=getattr(config, 'beta_schedule', 'linear'),
            timesteps=self.timesteps,
            linear_start=getattr(config, 'beta_start', 1e-4),
            linear_end=getattr(config, 'beta_end', 2e-2)
        )
        

        self.condition_dim = getattr(config, 'condition_dim', self.n_features * 2)
        
        print("🔧 Using CCDM noise network")
        noise_kwargs = {
            'context_dim': self.condition_dim,
            'num_steps': self.timesteps,
            'ccdm_step_hidden_dim': 128,
            'ccdm_n_heads': 4,
            'ccdm_n_depth': 4,
            'ccdm_mlp_ratio': 1.0,
            'ccdm_attn_dropout': 0.1,
            'ccdm_n_emb': 4,
            'ccdm_non_attn': False,
            'ccdm_use_ushape': True,
            'ccdm_depth_per_stage': (3, 3, 3),
        }
        self.noise_net = create_noise_network(
            network_type='ccdm',
            d_model=self.n_features,
            **noise_kwargs
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.to(self.device)
        self._step_schedule_cache = {}
    
    def register_schedule(self, given_betas=None, beta_schedule="linear", timesteps=1000,
                           linear_start=1e-4, linear_end=2e-2):
        """Register DDPM noise schedule."""
        if given_betas is not None:
            betas = given_betas
        else:
            betas = make_beta_schedule(beta_schedule, timesteps, linear_start, linear_end)
        
        if isinstance(betas, torch.Tensor):
            betas = betas.cpu().numpy()
        
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.linear_start = linear_start
        self.linear_end = linear_end
        assert alphas_cumprod.shape[0] == self.num_timesteps, 'alphas have to be defined for each timestep'

        to_torch = lambda x: torch.tensor(x, dtype=torch.float32)

        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas', to_torch(alphas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod', to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        
        # log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))
    
    def q_sample(self, x_start, t, noise=None):
        """
        Sample from q(x_t | x_0).
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        return (extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)
    
    def predict_start_from_noise(self, x_t, t, noise):
        """
        Predict x_0 from noise prediction
        """
        return (extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise)
    

    
    def compute_loss(self, x, target_mask):
        B, L, _ = x.shape
        target_mask = target_mask.float()
        cond_mask = 1.0 - target_mask
 
        t = torch.randint(0, self.num_timesteps, (B,), device=x.device).long()
        noise = torch.randn_like(x)
        x_t_full = self.q_sample(x_start=x, t=t, noise=noise)
        x_in = cond_mask * x + target_mask * x_t_full
        cond = torch.cat([cond_mask * x, cond_mask], dim=2)

        pred = self.noise_net(x_in, t, context=cond)
        loss = ((noise - pred)**2 * target_mask).sum() / target_mask.sum().clamp_min(1.)

        recon_loss = torch.tensor(0.0, device=x.device)
        return loss, recon_loss


    

    @torch.no_grad()
    def impute(self, observed_data, target_mask, num_steps=50):
        """
        DDPM sampling with skip steps and masked imputation.
        """
        B = observed_data.shape[0]
        target_mask = target_mask.float()
        cond_mask = 1.0 - target_mask

        num_steps = int(max(1, num_steps))
        eta = 1.0
        t_schedule = self._get_sampling_steps(num_steps)

        total_steps = t_schedule.shape[0]
        x_t = torch.randn_like(observed_data)

        for s in range(total_steps):
            t = t_schedule[s]
            t_b = t.repeat(B)

            x_in = cond_mask * observed_data + target_mask * x_t
            cond = torch.cat([cond_mask * observed_data, cond_mask], dim=2)
            eps_t = self.noise_net(x_in, t_b, context=cond)

            alpha_bar_t = extract_into_tensor(self.alphas_cumprod, t_b, x_t.shape)
            if s == total_steps - 1:
                alpha_bar_prev = torch.ones_like(alpha_bar_t)
            else:
                t_prev = t_schedule[s + 1].repeat(B)
                alpha_bar_prev = extract_into_tensor(self.alphas_cumprod, t_prev, x_t.shape)
            x0_hat = (x_t - torch.sqrt(1.0 - alpha_bar_t) * eps_t) / torch.sqrt(alpha_bar_t)
            variance = ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)) * (1.0 - alpha_bar_t / alpha_bar_prev)
            variance = variance.clamp(min=0.0)
            sigma = torch.sqrt(variance) * eta
            std_eps = torch.sqrt(((1.0 - alpha_bar_prev) - (eta ** 2) * variance).clamp(min=0.0))
            noise = torch.randn_like(x_t) if s < total_steps - 1 else 0.0
            x_t = torch.sqrt(alpha_bar_prev) * x0_hat + std_eps * eps_t + sigma * noise

            x_t = target_mask * x_t + cond_mask * observed_data

        return x_t.detach()

    def _get_sampling_steps(self, num_steps):
        num_steps = int(max(1, num_steps))
        if num_steps in self._step_schedule_cache:
            return self._step_schedule_cache[num_steps]
        total = self.num_timesteps
        if num_steps >= total:
            indices = np.arange(total - 1, -1, -1, dtype=np.int64)
        else:
            base = np.linspace(0, total - 1, num_steps, dtype=int).tolist()
            base = sorted(set(base))
            if 0 not in base:
                base.insert(0, 0)
            if (total - 1) not in base:
                base.append(total - 1)
            indices = np.array(base[::-1], dtype=np.int64)
        steps = torch.from_numpy(indices).to(self.alphas_cumprod.device)
        self._step_schedule_cache[num_steps] = steps
        return steps
