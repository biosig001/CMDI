"""
Sampler utilities for DDPM-style models.
"""

import torch
import torch.nn as nn
from typing import Callable


def euler_sampler(velocity_net: nn.Module, z0: torch.Tensor, num_steps: int = 50, 
                  direction: str = 'forward', condition=None) -> torch.Tensor:
    """
    Euler sampler (first-order integration).
    """
    dt = 1.0 / num_steps
    z = z0.clone()
    
    for i in range(num_steps):
        if direction == 'forward':
            t = torch.full((z0.shape[0],), i * dt, device=z0.device)
        else:  # reverse
            t = torch.full((z0.shape[0],), 1.0 - i * dt, device=z0.device)
        
        if condition is not None:
            velocity = velocity_net(t, z, condition)
        else:
            velocity = velocity_net(t, z)
        
        velocity = torch.clamp(velocity, -10.0, 10.0)
        
        if direction == 'forward':
            z = z + dt * velocity
        else:  # reverse
            z = z - dt * velocity
            
    return z


def heun_sampler(velocity_net: nn.Module, z0: torch.Tensor, num_steps: int = 50,
                 direction: str = 'forward', condition=None) -> torch.Tensor:
    """
    Heun sampler (second-order predictor-corrector).
    """
    dt = 1.0 / num_steps
    z = z0.clone()
    
    for i in range(num_steps):
        if direction == 'forward':
            t = torch.full((z0.shape[0],), i * dt, device=z0.device)
        else:  # reverse
            t = torch.full((z0.shape[0],), 1.0 - i * dt, device=z0.device)
        
        if condition is not None:
            velocity1 = velocity_net(t, z, condition)
        else:
            velocity1 = velocity_net(t, z)
        velocity1 = torch.clamp(velocity1, -10.0, 10.0)
        
        if direction == 'forward':
            z_temp = z + dt * velocity1
            t_next = torch.full((z0.shape[0],), (i + 1) * dt, device=z0.device) if i < num_steps - 1 else t
        else:  # reverse
            z_temp = z - dt * velocity1
            t_next = torch.full((z0.shape[0],), 1.0 - (i + 1) * dt, device=z0.device) if i < num_steps - 1 else t
        
        if condition is not None:
            velocity2 = velocity_net(t_next, z_temp, condition)
        else:
            velocity2 = velocity_net(t_next, z_temp)
        velocity2 = torch.clamp(velocity2, -10.0, 10.0)
        
        velocity_avg = 0.5 * (velocity1 + velocity2)
        
        if direction == 'forward':
            z = z + dt * velocity_avg
        else:  # reverse
            z = z - dt * velocity_avg
            
    return z


def rk4_sampler(velocity_net: nn.Module, z0: torch.Tensor, num_steps: int = 50,
                direction: str = 'forward', condition=None) -> torch.Tensor:
    """
    RK4 sampler (fourth-order integration).
    """
    dt = 1.0 / num_steps
    z = z0.clone()
    
    for i in range(num_steps):
        if direction == 'forward':
            t = torch.full((z0.shape[0],), i * dt, device=z0.device)
        else:  # reverse
            t = torch.full((z0.shape[0],), 1.0 - i * dt, device=z0.device)
        
        if condition is not None:
            k1 = velocity_net(t, z, condition)
        else:
            k1 = velocity_net(t, z)
        k1 = torch.clamp(k1, -10.0, 10.0)
        
        z1 = z + (dt / 2) * k1 * (1 if direction == 'forward' else -1)
        t1 = t + dt / 2 * (1 if direction == 'forward' else -1)
        if condition is not None:
            k2 = velocity_net(t1, z1, condition)
        else:
            k2 = velocity_net(t1, z1)
        k2 = torch.clamp(k2, -10.0, 10.0)
        
        z2 = z + (dt / 2) * k2 * (1 if direction == 'forward' else -1)
        if condition is not None:
            k3 = velocity_net(t1, z2, condition)
        else:
            k3 = velocity_net(t1, z2)
        k3 = torch.clamp(k3, -10.0, 10.0)
        
        z3 = z + dt * k3 * (1 if direction == 'forward' else -1)
        t2 = t + dt * (1 if direction == 'forward' else -1)
        if condition is not None:
            k4 = velocity_net(t2, z3, condition)
        else:
            k4 = velocity_net(t2, z3)
        k4 = torch.clamp(k4, -10.0, 10.0)
        
        velocity_avg = (k1 + 2*k2 + 2*k3 + k4) / 6
        
        if direction == 'forward':
            z = z + dt * velocity_avg
        else:  # reverse
            z = z - dt * velocity_avg
            
    return z


def adaptive_euler_sampler(velocity_net: nn.Module, z0: torch.Tensor, num_steps: int = 50,
                          direction: str = 'forward', tol: float = 1e-3, condition=None) -> torch.Tensor:
    """
    Adaptive Euler sampler based on local error.
    """
    dt = 1.0 / num_steps
    z = z0.clone()
    
    for i in range(num_steps):
        if direction == 'forward':
            t = torch.full((z0.shape[0],), i * dt, device=z0.device)
        else:  # reverse
            t = torch.full((z0.shape[0],), 1.0 - i * dt, device=z0.device)
        
        if condition is not None:
            velocity = velocity_net(t, z, condition)
        else:
            velocity = velocity_net(t, z)
        velocity = torch.clamp(velocity, -10.0, 10.0)
        
        if direction == 'forward':
            z_full = z + dt * velocity
        else:
            z_full = z - dt * velocity
        
        half_dt = dt / 2
        if direction == 'forward':
            z_half1 = z + half_dt * velocity
            t_half = t + half_dt
            if condition is not None:
                velocity_half = velocity_net(t_half, z_half1, condition)
            else:
                velocity_half = velocity_net(t_half, z_half1)
            velocity_half = torch.clamp(velocity_half, -10.0, 10.0)
            z_half2 = z_half1 + half_dt * velocity_half
        else:
            z_half1 = z - half_dt * velocity
            t_half = t - half_dt
            if condition is not None:
                velocity_half = velocity_net(t_half, z_half1, condition)
            else:
                velocity_half = velocity_net(t_half, z_half1)
            velocity_half = torch.clamp(velocity_half, -10.0, 10.0)
            z_half2 = z_half1 - half_dt * velocity_half
        
        error = torch.norm(z_half2 - z_full, dim=[1, 2], p=2)
        
        use_precise = error.mean() < tol
        z = z_half2 if use_precise else z_full
            
    return z


def midpoint_sampler(velocity_net: nn.Module, z0: torch.Tensor, num_steps: int = 50,
                    direction: str = 'forward', condition=None) -> torch.Tensor:
    """
    Midpoint sampler (second-order integration).
    """
    dt = 1.0 / num_steps
    z = z0.clone()
    
    for i in range(num_steps):
        if direction == 'forward':
            t = torch.full((z0.shape[0],), i * dt, device=z0.device)
        else:  # reverse
            t = torch.full((z0.shape[0],), 1.0 - i * dt, device=z0.device)
        
        t_mid = t + (dt / 2) * (1 if direction == 'forward' else -1)
        
        if condition is not None:
            velocity1 = velocity_net(t, z, condition)
        else:
            velocity1 = velocity_net(t, z)
        velocity1 = torch.clamp(velocity1, -10.0, 10.0)
        
        z_mid = z + (dt / 2) * velocity1 * (1 if direction == 'forward' else -1)
        
        if condition is not None:
            velocity_mid = velocity_net(t_mid, z_mid, condition)
        else:
            velocity_mid = velocity_net(t_mid, z_mid)
        velocity_mid = torch.clamp(velocity_mid, -10.0, 10.0)
        
        if direction == 'forward':
            z = z + dt * velocity_mid
        else:  # reverse
            z = z - dt * velocity_mid
            
    return z


SAMPLER_REGISTRY = {
    'euler': euler_sampler,
    'heun': heun_sampler,
    'rk4': rk4_sampler,
    'adaptive_euler': adaptive_euler_sampler,
    'midpoint': midpoint_sampler,
}


def get_sampler(sampler_name: str) -> Callable:
    """
    Fetch a sampler function by name.
    """
    if sampler_name not in SAMPLER_REGISTRY:
        available_samplers = list(SAMPLER_REGISTRY.keys())
        raise ValueError(f"Unknown sampler: {sampler_name}. Available samplers: {available_samplers}")
    
    return SAMPLER_REGISTRY[sampler_name]


def ddpm_sample(noise_net: nn.Module, z0: torch.Tensor, num_steps: int = 50,
                direction: str = 'forward', sampler: str = 'ddim', condition=None, **kwargs) -> torch.Tensor:
    """
    Generic DDPM sampling entry point.
    """
    # Placeholder implementation.
    return z0
