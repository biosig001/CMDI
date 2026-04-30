"""
Frequency loss implementation for DIFF, based on CATCH's frequency criterion.
"""

import torch
import numpy as np
from einops import rearrange


class FrequencyLoss(torch.nn.Module):
    """Frequency domain loss for time series reconstruction."""
    
    def __init__(self, config, keep_dim=False, dim=None):
        super(FrequencyLoss, self).__init__()
        self.keep_dim = keep_dim
        self.dim = dim
        self.config = config
        
        # Choose FFT type
        if hasattr(config, 'auxi_mode') and config.auxi_mode == "rfft":
            self.fft = torch.fft.rfft
        else:
            self.fft = torch.fft.fft
            
        # Initialize mask if needed
        if hasattr(config, 'mask') and config.mask:
            self._generate_mask()
        else:
            self.mask = None

    def _generate_mask(self):
        """Generate frequency mask for selective frequency analysis."""
        if hasattr(self.config, 'add_noise') and self.config.add_noise and self.config.noise_amp > 0:
            seq_len = self.config.pred_len if hasattr(self.config, 'pred_len') else self.config.seq_len
            cutoff_freq_percentage = getattr(self.config, 'noise_freq_percentage', 0.1)
            
            if hasattr(self.config, 'auxi_mode') and self.config.auxi_mode == "rfft":
                cutoff_freq = int((seq_len // 2 + 1) * cutoff_freq_percentage)
                low_pass_mask = torch.ones(seq_len // 2 + 1)
                low_pass_mask[-cutoff_freq:] = 0.
            else:
                cutoff_freq = int(seq_len * cutoff_freq_percentage)
                low_pass_mask = torch.ones(seq_len)
                low_pass_mask[-cutoff_freq:] = 0.
                
            self.mask = low_pass_mask.reshape(1, -1, 1)
        else:
            self.mask = None

    def forward(self, outputs, batch_y):
        """
        Compute frequency domain loss.
        
        Args:
            outputs: Model outputs [B, L, F]
            batch_y: Target data [B, L, F]
            
        Returns:
            Frequency domain loss
        """
        if outputs.is_complex():
            frequency_outputs = outputs
        else:
            frequency_outputs = self.fft(outputs, dim=1)
            
        # Compute frequency domain target
        frequency_target = self.fft(batch_y, dim=1)
        
        # Choose frequency loss type
        auxi_type = getattr(self.config, 'auxi_type', 'mag')
        
        if auxi_type == 'complex':
            loss_auxi = frequency_outputs - frequency_target
        elif auxi_type == 'complex-phase':
            loss_auxi = (frequency_outputs - frequency_target).angle()
        elif auxi_type == 'complex-mag-phase':
            loss_auxi_mag = (frequency_outputs - frequency_target).abs()
            loss_auxi_phase = (frequency_outputs - frequency_target).angle()
            loss_auxi = torch.stack([loss_auxi_mag, loss_auxi_phase])
        elif auxi_type == 'phase':
            loss_auxi = frequency_outputs.angle() - frequency_target.angle()
        elif auxi_type == 'mag':
            loss_auxi = frequency_outputs.abs() - frequency_target.abs()
        elif auxi_type == 'mag-phase':
            loss_auxi_mag = frequency_outputs.abs() - frequency_target.abs()
            loss_auxi_phase = frequency_outputs.angle() - frequency_target.angle()
            loss_auxi = torch.stack([loss_auxi_mag, loss_auxi_phase])
        else:
            # Default to magnitude
            loss_auxi = frequency_outputs.abs() - frequency_target.abs()

        # Apply mask if available
        if self.mask is not None:
            self.mask = self.mask.to(loss_auxi.device)
            loss_auxi *= self.mask

        # Choose loss computation
        auxi_loss_type = getattr(self.config, 'auxi_loss', 'MSE')
        module_first = getattr(self.config, 'module_first', False)
        
        if auxi_loss_type == "MAE":
            if module_first:
                loss_auxi = loss_auxi.abs().mean(dim=self.dim, keepdim=self.keep_dim)
            else:
                loss_auxi = loss_auxi.mean(dim=self.dim, keepdim=self.keep_dim).abs()
        elif auxi_loss_type == "MSE":
            if module_first:
                loss_auxi = (loss_auxi.abs() ** 2).mean(dim=self.dim, keepdim=self.keep_dim)
            else:
                loss_auxi = (loss_auxi ** 2).mean(dim=self.dim, keepdim=self.keep_dim).abs()
        else:
            # Default MSE
            loss_auxi = (loss_auxi ** 2).mean(dim=self.dim, keepdim=self.keep_dim).abs()
            
        return loss_auxi


class FrequencyCriterion(torch.nn.Module):
    """Frequency criterion for anomaly detection, following CATCH's approach."""
    
    def __init__(self, config):
        super(FrequencyCriterion, self).__init__()
        self.metric = FrequencyLoss(config, dim=1, keep_dim=True)
        
        # Patch-based analysis parameters
        self.patch_size = getattr(config, 'inference_patch_size', 48)
        self.patch_stride = getattr(config, 'inference_patch_stride', 12)
        self.win_size = config.seq_len
        
        # Calculate patch parameters
        self.patch_num = int((self.win_size - self.patch_size) / self.patch_stride + 1)
        self.padding_length = self.win_size - (self.patch_size + (self.patch_num - 1) * self.patch_stride)

    def forward(self, outputs, batch_y):
        """
        Compute patch-based frequency loss for anomaly detection.
        
        Args:
            outputs: Model outputs [B, L, F]
            batch_y: Target data [B, L, F]
            
        Returns:
            Frequency loss per timestep [B, L, F]
        """
        # Extract patches from outputs and targets
        output_patch = outputs.unfold(dimension=1, size=self.patch_size, step=self.patch_stride)
        b, n, c, p = output_patch.shape
        output_patch = rearrange(output_patch, 'b n c p -> (b n) p c')
        
        y_patch = batch_y.unfold(dimension=1, size=self.patch_size, step=self.patch_stride)
        y_patch = rearrange(y_patch, 'b n c p -> (b n) p c')

        # Compute frequency loss for each patch
        main_part_loss = self.metric(output_patch, y_patch)
        main_part_loss = main_part_loss.repeat(1, self.patch_size, 1)
        main_part_loss = rearrange(main_part_loss, '(b n) p c -> b n p c', b=b)

        # Map patch losses back to original timesteps
        end_point = self.patch_size + (self.patch_num - 1) * self.patch_stride - 1
        start_indices = np.array(range(0, end_point, self.patch_stride))
        end_indices = start_indices + self.patch_size

        indices = torch.tensor([range(start_indices[i], end_indices[i]) for i in range(n)]).unsqueeze(0).unsqueeze(-1)
        indices = indices.repeat(b, 1, 1, c).to(main_part_loss.device)
        
        main_loss = torch.zeros((b, n, self.win_size - self.padding_length, c)).to(main_part_loss.device)
        main_loss.scatter_(dim=2, index=indices, src=main_part_loss)

        # Average overlapping patches
        non_zero_cnt = torch.count_nonzero(main_loss, dim=1)
        non_zero_cnt = torch.clamp(non_zero_cnt, min=1)  # Avoid division by zero
        main_loss = main_loss.sum(1) / non_zero_cnt

        # Handle padding if necessary
        if self.padding_length > 0:
            padding_loss = self.metric(outputs[:, -self.padding_length:, :], 
                                     batch_y[:, -self.padding_length:, :])
            padding_loss = padding_loss.repeat(1, self.padding_length, 1)
            total_loss = torch.concat([main_loss, padding_loss], dim=1)
        else:
            total_loss = main_loss
            
        return total_loss 