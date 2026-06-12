import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Any
import math


class IJEPAOptimizer:
    def __init__(self,
                 model: nn.Module,
                 total_epochs: int,
                 lr: float = 0.001,
                 min_lr: float = 1e-6,
                 warmup_epochs: int = 15,
                 weight_decay_start: float = 0.04,
                 weight_decay_end: float = 0.4,
                 bias_lr_scale: float = 1.0,
                 layer_decay: float = 1.0,
                 betas: tuple = (0.9, 0.999),
                 eps: float = 1e-8):
        
        self.model = model
        self.lr = lr
        self.min_lr = min_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.weight_decay_start = weight_decay_start
        self.weight_decay_end = weight_decay_end
        self.bias_lr_scale = bias_lr_scale
        self.layer_decay = layer_decay
        self.betas = betas
        self.eps = eps
        
        self.current_epoch = 0
        self.momentum = 0.996
        
        self.param_groups = self._create_param_groups()
        self.optimizer = torch.optim.AdamW(
            self.param_groups,
            lr=self.lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay_start
        )
        
        self.scheduler = self._create_scheduler()
    
    def _create_param_groups(self):
        """
        Create parameter groups with layer decay and bias lr scale.
        """
        no_decay = []
        decay = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
                
            if param.ndim == 1 or name.endswith('.bias'):
                no_decay.append(param)
            else:
                decay.append(param)
        
        param_groups = [
            {'params': no_decay, 'weight_decay': 0.0},
            {'params': decay, 'weight_decay': self.weight_decay_start}
        ]
        
        return param_groups
    
    def _create_scheduler(self):
        """
        Create cosine learning rate scheduler with warmup.
        """
        warmup_steps = self.warmup_epochs
        total_steps = self.total_epochs
        
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps)
                return 0.5 * (1 + math.cos(math.pi * progress))
        
        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def step(self):
        """Perform optimization step."""
        self.optimizer.step()
    
    def zero_grad(self):
        """Zero gradients."""
        self.optimizer.zero_grad()
    
    def update_learning_rate(self, epoch):
        """
        Update learning rate based on epoch with linear warmup and cosine decay.
        """
        self.current_epoch = epoch
        
        if epoch < self.warmup_epochs:
            lr = self.lr * epoch / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.lr - self.min_lr) * (1 + math.cos(math.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            if 'lr_scale' in param_group:
                param_group['lr'] = lr * param_group['lr_scale']
            else:
                param_group['lr'] = lr
        
        return lr
    
    def update_weight_decay(self, epoch):
        """
        Update weight decay linearly throughout pretraining.
        """
        if epoch < self.total_epochs:
            progress = epoch / self.total_epochs
            weight_decay = self.weight_decay_start + (self.weight_decay_end - self.weight_decay_start) * progress
        else:
            weight_decay = self.weight_decay_end
        
        for i, param_group in enumerate(self.optimizer.param_groups):
            if i == 0:
                param_group['weight_decay'] = 0.0
            else:
                param_group['weight_decay'] = weight_decay
        
        return weight_decay
    
    def get_momentum(self, epoch):
        """
        Get EMA momentum value, linearly increasing to 1.0.
        """
        if epoch < self.total_epochs:
            progress = epoch / self.total_epochs
            momentum = 0.996 + 0.004 * progress
        else:
            momentum = 1.0
        return momentum
    
    def state_dict(self):
        return {
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'epoch': self.current_epoch
        }
    
    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict['optimizer'])
        self.scheduler.load_state_dict(state_dict['scheduler'])
        self.current_epoch = state_dict['epoch']


class EMA:
    """
    Exponential Moving Average for model parameters.
    """
    def __init__(self, model: nn.Module, momentum: float = 0.996):
        self.model = model
        self.momentum = momentum
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self, momentum: Optional[float] = None):
        if momentum is None:
            momentum = self.momentum
            
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_avg = (1.0 - momentum) * param.data + momentum * self.shadow[name]
                self.shadow[name] = new_avg
    
    def apply_shadow(self):
        """Apply EMA weights to the model."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        """Restore original weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}
    
    def get_momentum(self, epoch, total_epochs):
        """Calculate momentum as it increases linearly to 1.0."""
        if epoch < total_epochs:
            progress = epoch / total_epochs
            return 0.996 + 0.004 * progress
        return 1.0


class IJEPAEvaluator:
    """
    Evaluator for I-JEPA downstream tasks.
    """
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model
        self.device = device
    
    @torch.no_grad()
    def extract_features(self, x: torch.Tensor, layer_indices: Optional[list] = None):
        """
        Extract features from model.
        
        Args:
            x: Input images
            layer_indices: Indices of layers to extract from (default: last layer)
            
        Returns:
            Features tensor
        """
        self.model.eval()
        
        x = self.model.patch_embed(x)
        x = x + self.model.pos_embed
        
        all_features = []
        
        for i, blk in enumerate(self.model.blocks):
            x = blk(x)
            if layer_indices and i in layer_indices:
                all_features.append(x.mean(dim=1))
        
        if not all_features:
            x = self.model.norm(x)
            return x.mean(dim=1)
        
        return torch.cat(all_features, dim=-1) if len(all_features) > 1 else all_features[0]
    
    def linear_evaluate(self, 
                       train_loader: torch.utils.data.DataLoader,
                       val_loader: torch.utils.data.DataLoader,
                       num_epochs: int = 100,
                       lr: float = 0.01,
                       weight_decay: float = 0.0005,
                       device: str = 'cuda'):
        """
        Linear evaluation protocol.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs to train linear probe
            lr: Learning rate
            weight_decay: Weight decay
            device: Device to run on
        """
        self.model.eval()
        
        in_features = self.model.embed_dim
        linear_head = nn.Linear(in_features, num_classes=1000).to(device)
        
        optimizer = torch.optim.AdamW(
            linear_head.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(num_epochs):
            linear_head.train()
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                
                features = self.extract_features(images)
                outputs = linear_head(features)
                
                loss = criterion(outputs, labels)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            scheduler.step()
            
            linear_head.eval()
            correct = 0
            total = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    features = self.extract_features(images)
                    outputs = linear_head(features)
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()
            
            accuracy = 100. * correct / total
            print(f'Epoch {epoch+1}/{num_epochs}, Accuracy: {accuracy:.2f}%')
        
        return linear_head
    
    def evaluate_lowshot(self,
                         model: nn.Module,
                         train_loader: torch.utils.data.DataLoader,
                         val_loader: torch.utils.data.DataLoader,
                         num_classes: int = 1000,
                         device: str = 'cuda'):
        """
        Low-shot evaluation protocol for fine-tuning.
        
        Args:
            model: I-JEPA model
            train_loader: Training data loader
            val_loader: Validation data loader
            num_classes: Number of output classes
            device: Device to run on
        """
        model.eval()
        
        head = nn.Linear(model.embed_dim, num_classes).to(device)
        
        optimizer = torch.optim.AdamW(
            head.parameters(),
            lr=3e-5,
            weight_decay=5e-2 if 'large' in str(model) else 4e-1
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        for epoch in range(50):
            head.train()
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                
                with torch.no_grad():
                    features = self.extract_features(images)
                
                outputs = head(features)
                loss = criterion(outputs, labels)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            scheduler.step()
            
            head.eval()
            correct = 0
            total = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    features = self.extract_features(images)
                    outputs = head(features)
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()
            
            print(f'Epoch {epoch+1}/50, Accuracy: {100.*correct/total:.2f}%')
        
        return head


def create_ijepa_optimizer(model: nn.Module, 
                           total_epochs: int,
                           batch_size: int = 2048,
                           base_lr: float = 1e-3,
                           min_lr: float = 1e-6,
                           warmup_epochs: int = 15,
                           weight_decay_start: float = 0.04,
                           weight_decay_end: float = 0.4) -> IJEPAOptimizer:
    """
    Factory function to create I-JEPA optimizer.
    
    Args:
        model: I-JEPA model
        total_epochs: Total pretraining epochs
        batch_size: Training batch size
        base_lr: Base learning rate
        min_lr: Minimum learning rate after decay
        warmup_epochs: Number of warmup epochs
        weight_decay_start: Initial weight decay
        weight_decay_end: Final weight decay
        
    Returns:
        IJEPAOptimizer instance
    """
    return IJEPAOptimizer(
        model=model,
        lr=base_lr,
        min_lr=min_lr,
        warmup_epochs=warmup_epochs,
        total_epochs=total_epochs,
        weight_decay_start=weight_decay_start,
        weight_decay_end=weight_decay_end
    )