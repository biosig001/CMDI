import numpy as np
import torch
from typing import Tuple, Literal, Sequence
from torch.utils.data import DataLoader, Dataset
import random




def get_multiple_complementary_masks(
    data_shape: Tuple[int, ...], 
    num_masks: int = 2,
    strategy: Literal["block", "multi_scale_block"] = "block",
    scale_set: Sequence[int] = (4, 16, 64),
    block_size: int = 8,
    device: str = "cuda",
    mask_type: Literal["condition", "missing"] = "missing"
) -> Tuple[torch.Tensor, ...]:
    """Generate multiple complementary masks."""
    if num_masks < 2:
        raise ValueError("num_masks must be at least 2")
    
    if len(data_shape) < 2:
        raise ValueError("data_shape must include batch and seq_len dimensions")
    
    batch_size, seq_len = data_shape[:2]
    feature_dims = data_shape[2:] if len(data_shape) > 2 else ()
    
    individual_mask_ratio = 1.0 / num_masks
    
    masks = []
    
    if strategy == "block":
        masks = _get_multiple_block_masks(
            data_shape, num_masks, individual_mask_ratio, block_size, device
        )
    elif strategy == "multi_scale_block":
        block_size = scale_set[np.random.randint(0, len(scale_set))]
        masks = _get_multiple_block_masks(
            data_shape, num_masks, individual_mask_ratio, block_size, device
        )
    else:
        raise ValueError(f"Unsupported mask strategy: {strategy}")
    
    if mask_type == "condition":
        masks = [~mask for mask in masks]
    
    return tuple(masks)




def _get_multiple_block_masks(
    data_shape: Tuple[int, ...],
    num_masks: int,
    individual_mask_ratio: float,
    block_size: int,
    device: str
) -> Tuple[torch.Tensor, ...]:
    """Generate complementary block masks with full coverage."""
    if len(data_shape) < 2:
        raise ValueError("data_shape must have at least 2 dimensions")
    
    batch_size, seq_len = data_shape[0], data_shape[1]
    feature_dims = data_shape[2:] if len(data_shape) > 2 else ()
    
    num_blocks = (seq_len + block_size - 1) // block_size
    
    masks = []
    
    for b in range(batch_size):
        batch_masks = []
        
        shuffled_indices = torch.randperm(num_blocks, device=device)
        blocks_per_mask = int(individual_mask_ratio * num_blocks)
        
        for mask_idx in range(num_masks - 1):
            start_idx = mask_idx * blocks_per_mask
            end_idx = start_idx + blocks_per_mask
            
            selected_blocks = shuffled_indices[start_idx:end_idx]
            
            block_mask = torch.zeros(num_blocks, dtype=torch.bool, device=device)
            block_mask[selected_blocks] = True
            
            mask_seq = torch.zeros(seq_len, dtype=torch.bool, device=device)
            
            for block_idx in range(num_blocks):
                start_pos = block_idx * block_size
                end_pos = min(start_pos + block_size, seq_len)
                
                if block_mask[block_idx]:
                    mask_seq[start_pos:end_pos] = True
            
            batch_masks.append(mask_seq)
        
        remaining_blocks = shuffled_indices[(num_masks - 1) * blocks_per_mask:]
        block_mask = torch.zeros(num_blocks, dtype=torch.bool, device=device)
        block_mask[remaining_blocks] = True
        
        mask_seq = torch.zeros(seq_len, dtype=torch.bool, device=device)
        
        for block_idx in range(num_blocks):
            start_pos = block_idx * block_size
            end_pos = min(start_pos + block_size, seq_len)
            
            if block_mask[block_idx]:
                mask_seq[start_pos:end_pos] = True
        
        batch_masks.append(mask_seq)
        
        if len(data_shape) > 2:
            batch_masks = [mask.unsqueeze(-1).expand(seq_len, *feature_dims) for mask in batch_masks]
        
        masks.append(batch_masks)
    
    final_masks = []
    for mask_idx in range(num_masks):
        mask_tensor = torch.stack([masks[b][mask_idx] for b in range(batch_size)], dim=0)
        final_masks.append(mask_tensor)
  
    
    return tuple(final_masks)


class ImputeSegLoader(Dataset):
    """
    Data loader for imputation-based anomaly detection.
    """
    
    def __init__(self, data, win_size, step, mode="train", 
                 mask_strategy="block", block_size=8, scale_set=(4, 8, 12),
                 num_mask_cache=10, num_masks=2):
        self.mode = mode
        self.step = step
        self.win_size = win_size
        self.data = data
        self.test_labels = data
        self.mask_strategy = mask_strategy
        self.block_size = block_size
        self.scale_set = scale_set
        self.num_mask_cache = num_mask_cache
        self.num_masks = num_masks
        
        if self.mode == "train":
            self.original_length = (self.data.shape[0] - self.win_size) // self.step + 1
        elif self.mode == "val":
            self.original_length = (self.data.shape[0] - self.win_size) // self.step + 1
        elif self.mode == "test":
            self.original_length = (self.data.shape[0] - self.win_size) // self.step + 1
        else:
            self.original_length = (self.data.shape[0] - self.win_size) // self.win_size + 1
        
        self.length = self.original_length
        
        print(f"🔄 Precomputing mask cache... ({self.num_mask_cache} masks)")
        self.mask_cache = self._precompute_mask_cache()
        print("✅ Mask cache precomputed")

    def _precompute_mask_cache(self):
        mask_cache = []
        data_shape = (1, self.win_size, self.data.shape[1])
        
        for i in range(self.num_mask_cache):
            masks = get_multiple_complementary_masks(
                data_shape, 
                num_masks=self.num_masks,
                strategy=self.mask_strategy,  
                block_size=self.block_size,
                scale_set=self.scale_set,
                device="cpu"
            )
            mask_cache.append(masks[np.random.randint(0, self.num_masks)].squeeze(0))
        
        return mask_cache
    
    def __len__(self):
        return self.length

    def __getitem__(self, index):
        original_index = index
        
        original_index_pos = original_index * self.step
        if self.mode == "train":
            batch_x = np.float32(self.data[original_index_pos:original_index_pos + self.win_size])
            batch_y = np.float32(self.test_labels[0:self.win_size])
        elif self.mode == 'val':
            batch_x = np.float32(self.data[original_index_pos:original_index_pos + self.win_size])
            batch_y = np.float32(self.test_labels[0:self.win_size])
        elif self.mode == 'test':
            batch_x = np.float32(self.data[original_index_pos:original_index_pos + self.win_size])
            batch_y = np.float32(self.test_labels[original_index_pos:original_index_pos + self.win_size])
        else:
            batch_x = np.float32(self.data[
                original_index_pos // self.step * self.win_size:original_index_pos // self.step * self.win_size + self.win_size])
            batch_y = np.float32(self.test_labels[
                original_index_pos // self.step * self.win_size:original_index_pos // self.step * self.win_size + self.win_size])
        
        mask = self.mask_cache[random.randint(0, self.num_mask_cache - 1)]
        
        return batch_x, batch_y, mask


def impute_anomaly_detection_data_provider(
    data, 
    batch_size, 
    win_size=100, 
    step=100, 
    mode='train',
    mask_strategy="block",
    block_size=8,
    scale_set=(4, 8, 12),
    num_mask_cache=10,
    num_masks=2
):
    """Build a DataLoader for imputation-based anomaly detection."""
    dataset = ImputeSegLoader(
        data, 
        win_size, 
        1, 
        mode,
        mask_strategy=mask_strategy,
        block_size=block_size,
        scale_set=scale_set,
        num_mask_cache=num_mask_cache,
        num_masks=num_masks
    )

    shuffle = False
    if mode == 'train' or mode == 'val':
        shuffle = True

    data_loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=2,
        persistent_workers = True,
        prefetch_factor=2,
        pin_memory=True,
        drop_last=False
    )
    return data_loader
