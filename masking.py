import torch
import numpy as np
from typing import List, Tuple, Optional


def sample_random_block_mask(num_patches: int, 
                              scale_range: Tuple[float, float] = (0.075, 0.2),
                              aspect_ratio_range: Tuple[float, float] = (0.75, 1.5),
                              device: str = 'cuda') -> torch.Tensor:
    """
    Sample a random block mask from a grid of patches.
    
    Args:
        num_patches: Total number of patches (N = H*W)
        scale_range: Range for the fraction of image to cover (0.075, 0.2)
        aspect_ratio_range: Range for aspect ratio (0.75, 1.5)
        device: Device to create mask on
        
    Returns:
        Boolean mask tensor of shape (num_patches,)
    """
    h = w = int(np.sqrt(num_patches))
    
    scale = np.random.uniform(scale_range[0], scale_range[1])
    aspect_ratio = np.random.uniform(aspect_ratio_range[0], aspect_ratio_range[1])
    
    area = num_patches * scale
    h_mask = int(np.sqrt(area / aspect_ratio))
    w_mask = int(h_mask * aspect_ratio)
    
    h_mask = min(h_mask, h)
    w_mask = min(w_mask, w)
    
    top = np.random.randint(0, h - h_mask + 1) if h > h_mask else 0
    left = np.random.randint(0, w - w_mask + 1) if w > w_mask else 0
    
    mask = torch.zeros(num_patches, dtype=torch.bool, device=device)
    
    for i in range(top, top + h_mask):
        for j in range(left, left + w_mask):
            idx = i * w + j
            if idx < num_patches:
                mask[idx] = True
    
    return mask


def sample_target_block_masks(num_patches: int, 
                                num_blocks: int = 4,
                                scale_range: Tuple[float, float] = (0.075, 0.2),
                                aspect_ratio_range: Tuple[float, float] = (0.75, 1.5),
                                device: str = 'cuda') -> List[torch.Tensor]:
    """
    Sample multiple target block masks.
    
    Args:
        num_patches: Total number of patches
        num_blocks: Number of target blocks to sample
        scale_range: Range for block scale
        aspect_ratio_range: Range for aspect ratio
        
    Returns:
        List of boolean mask tensors
    """
    masks = []
    for _ in range(num_blocks):
        mask = sample_random_block_mask(
            num_patches, 
            scale_range=scale_range, 
            aspect_ratio_range=aspect_ratio_range,
            device=device
        )
        masks.append(mask)
    return masks


def sample_context_block_mask(num_patches: int,
                               target_masks: List[torch.Tensor],
                               scale_range: Tuple[float, float] = (0.85, 1.0),
                               aspect_ratio_range: Tuple[float, float] = (0.75, 1.5),
                               device: str = 'cuda') -> torch.Tensor:
    """
    Sample a context block mask that does not overlap with target masks.
    
    Args:
        num_patches: Total number of patches
        target_masks: List of target block masks to avoid
        scale_range: Range for context block scale
        aspect_ratio_range: Range for aspect ratio
        
    Returns:
        Boolean mask tensor for context
    """
    combined_target_mask = torch.zeros(num_patches, dtype=torch.bool, device=device)
    for t_mask in target_masks:
        combined_target_mask |= t_mask
    
    while True:
        context_mask = sample_random_block_mask(
            num_patches,
            scale_range=scale_range,
            aspect_ratio_range=aspect_ratio_range,
            device=device
        )
        
        overlap = context_mask & combined_target_mask
        if overlap.sum() == 0 or not context_mask.any():
            break
        
        context_mask = context_mask ^ overlap
        
        if context_mask.sum() < num_patches * scale_range[0]:
            context_mask = ~combined_target_mask
            break
    
    return context_mask


class MultiBlockMaskCollator:
    """
    Collator that generates multi-block target masks and context masks.
    """
    def __init__(self,
                 target_scale_range: Tuple[float, float] = (0.075, 0.2),
                 target_aspect_ratio_range: Tuple[float, float] = (0.75, 1.5),
                 context_scale_range: Tuple[float, float] = (0.85, 1.0),
                 context_aspect_ratio_range: Tuple[float, float] = (0.75, 1.5),
                 num_target_blocks: int = 4,
                 device: str = 'cuda'):
        self.target_scale_range = target_scale_range
        self.target_aspect_ratio_range = target_aspect_ratio_range
        self.context_scale_range = context_scale_range
        self.context_aspect_ratio_range = context_aspect_ratio_range
        self.num_target_blocks = num_target_blocks
        self.device = device
    
    def __call__(self, batch):
        """
        Generate masks for a batch.
        
        Args:
            batch: List of (image, label) tuples
            
        Returns:
            images: Batch of images
            target_masks: List of target masks for each sample
            context_mask: Context mask for each sample
        """
        images = torch.stack([item[0] for item in batch])
        labels = [item[1] for item in batch]
        
        B = images.shape[0]
        num_patches = images.shape[2] // 16 * images.shape[3] // 16
        
        target_masks = []
        context_masks = []
        
        for i in range(B):
            num_p = 14 * 14 if images.shape[2] == 224 else 16 * 16
            
            t_masks = sample_target_block_masks(
                num_p,
                num_blocks=self.num_target_blocks,
                scale_range=self.target_scale_range,
                aspect_ratio_range=self.target_aspect_ratio_range,
                device=images.device
            )
            
            c_mask = sample_context_block_mask(
                num_p,
                target_masks=t_masks,
                scale_range=self.context_scale_range,
                aspect_ratio_range=self.context_aspect_ratio_range,
                device=images.device
            )
            
            target_masks.append(t_masks)
            context_masks.append(c_mask)
        
        return images, target_masks, context_masks


def get_masked_tokens(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Extract masked patches from input tensor.
    
    Args:
        x: Tensor of shape (B, N, D) where N is number of patches
        mask: Boolean mask of shape (B, N)
        
    Returns:
        Masked patches of shape (sum(valid), D)
    """
    B = x.shape[0]
    masked_patches = []
    
    for i in range(B):
        m = mask[i]
        if m.any():
            masked_patches.append(x[i, m])
    
    if len(masked_patches) == 0:
        return torch.empty(0, x.shape[-1], device=x.device)
    
    return torch.cat(masked_patches, dim=0)


def create_context_mask_from_indices(num_patches: int, 
                                      indices_list: List[List[int]],
                                      device: str = 'cuda') -> List[torch.Tensor]:
    """
    Create boolean masks from patch indices for context regions.
    
    Args:
        num_patches: Total number of patches
        indices_list: List of patch indices for each sample in batch
        device: Device to create masks on
        
    Returns:
        List of boolean masks
    """
    masks = []
    for indices in indices_list:
        mask = torch.zeros(num_patches, dtype=torch.bool, device=device)
        for idx in indices:
            if idx < num_patches:
                mask[idx] = True
        masks.append(mask)
    return masks


def get_target_tokens(x: torch.Tensor, masks: List[List[torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract target tokens for multiple blocks.
    
    Args:
        x: Tensor of shape (B, N, D)
        masks: List of target masks for each sample
        
    Returns:
        Concatenated target tokens and their count per sample
    """
    B = x.shape[0]
    target_tokens_list = []
    counts = []
    
    for i in range(B):
        for mask in masks[i]:
            if mask.any():
                target_tokens_list.append(x[i, mask])
                counts.append(mask.sum().item())
    
    if len(target_tokens_list) == 0:
        return torch.empty(0, x.shape[-1], device=x.device), torch.tensor([0], device=x.device)
    
    targets = torch.cat(target_tokens_list, dim=0)
    counts = torch.tensor(counts, device=x.device)
    
    return targets, counts