import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import numpy as np
from einops import rearrange, reduce, repeat
import os


def create_velocity_network(network_type, d_model, **kwargs):
    """
    Factory function to create velocity networks.
    
    Args:
        network_type: Type of network (  'diad', 'diad_conditional', 'latent_diffusion_unet')
        d_model: Model dimension
        **kwargs: Additional arguments specific to each network type
    
    Returns:
        velocity_network: The created velocity network
    """

    from .ccdm import CCDMNoiseNetwork
    return CCDMNoiseNetwork(
        feature_dim=d_model,
        context_dim=kwargs.get('context_dim', d_model * 2),
        num_steps=kwargs.get('num_steps', 1000),
        step_hidden_dim=kwargs.get('ccdm_step_hidden_dim', 128),
        n_heads=kwargs.get('ccdm_n_heads', 8),
        n_depth=kwargs.get('ccdm_n_depth', 4),
        mlp_ratio=kwargs.get('ccdm_mlp_ratio', 1.0),
        attn_dropout=kwargs.get('ccdm_attn_dropout', 0.1),
        n_emb=kwargs.get('ccdm_n_emb', 2),
        non_attn=kwargs.get('ccdm_non_attn', False),
        use_ushape=kwargs.get('ccdm_use_ushape', True),
        depth_per_stage=kwargs.get('ccdm_depth_per_stage', (2,2,2)),
    )







def create_noise_network(network_type, d_model, **kwargs):
    """
    Factory function to create noise prediction networks for DDPM.
    
    Args:
        network_type: Type of network ('transformer', 'tail_adaptive', 'unet', 'diffwave', 'diad', 'diad_conditional')
        d_model: Model dimension
        **kwargs: Additional arguments specific to each network type
    
    Returns:
        noise_network: The created noise prediction network
    """
    return create_velocity_network(network_type, d_model, **kwargs)
