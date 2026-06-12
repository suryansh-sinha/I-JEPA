import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import argparse
import os
from pathlib import Path
import time
from tqdm import tqdm

from model import build_ijepa, IJEPA
from masking import MultiBlockMaskCollator
from optimizer import IJEPAOptimizer, EMA


class ImageDataset(Dataset):
    def __init__(self, root_dir, transform=None, extensions=('.jpg', '.jpeg', '.png', '.bmp')):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.image_paths = []
        
        for ext in extensions:
            self.image_paths.extend(list(self.root_dir.glob(f'**/*{ext}')))
            self.image_paths.extend(list(self.root_dir.glob(f'**/*{ext.upper()}')))
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        from PIL import Image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        else:
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            image = transform(image)
        
        return image, 0


def create_default_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def create_eval_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    train_transform = create_default_transform()
    
    dataset = ImageDataset(args.data_path, transform=train_transform)
    
    collator = MultiBlockMaskCollator(
        target_scale_range=(0.075, 0.2),
        target_aspect_ratio_range=(0.75, 1.5),
        context_scale_range=(0.85, 1.0),
        context_aspect_ratio_range=(0.75, 1.5),
        num_target_blocks=4,
        device=device
    )
    
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True
    )
    
    model = build_ijepa(variant=args.variant)
    model = model.to(device)
    
    optimizer = IJEPAOptimizer(
        model=model,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs,
        total_epochs=args.epochs,
        weight_decay_start=args.weight_decay_start,
        weight_decay_end=args.weight_decay_end
    )
    
    ema = EMA(model, momentum=0.996)
    
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f'Starting pretraining for {args.epochs} epochs...')
    global_step = 0
    
    for epoch in range(args.start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')
        
        for batch_idx, (images, target_masks, context_masks) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            
            target_masks_device = []
            for t_masks in target_masks:
                target_masks_device.append([m.to(device) for m in t_masks])
            
            context_masks_device = [m.to(device) for m in context_masks]
            
            loss = model(images, target_masks=target_masks_device, context_mask=context_masks_device)
            
            optimizer.zero_grad()
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            momentum = optimizer.get_momentum(epoch)
            ema.update(momentum=momentum)
            
            epoch_loss += loss.item()
            global_step += 1
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{optimizer.optimizer.param_groups[1]["lr"]:.6f}'})
        
        avg_loss = epoch_loss / len(train_loader)
        
        lr = optimizer.update_learning_rate(epoch + 1)
        optimizer.update_weight_decay(epoch + 1)
        
        print(f'Epoch {epoch+1} | Loss: {avg_loss:.4f} | LR: {lr:.6f}')
        
        if (epoch + 1) % args.save_freq == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pt')
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'loss': avg_loss
            }, checkpoint_path)
            print(f'Saved checkpoint: {checkpoint_path}')
    
    final_path = os.path.join(args.output_dir, 'final_model.pt')
    torch.save({
        'epoch': args.epochs,
        'model': model.state_dict(),
        'config': {
            'variant': args.variant,
            'patch_size': 16 if '14' not in args.variant else 14,
            'embed_dim': {'b16': 768, 'l16': 1024, 'h16': 1280, 'h14': 1280, 'g16': 1408}[args.variant],
            'depth': {'b16': 12, 'l16': 24, 'h16': 32, 'h14': 32, 'g16': 40}[args.variant],
        }
    }, final_path)
    print(f'Training complete! Final model saved to: {final_path}')


def main():
    parser = argparse.ArgumentParser(description='I-JEPA Pretraining')
    parser.add_argument('--data_path', type=str, required=True, help='Path to training data')
    parser.add_argument('--output_dir', type=str, default='ijepa_output', help='Output directory')
    parser.add_argument('--variant', type=str, default='b16', 
                        choices=['b16', 'l16', 'h16', 'h14', 'g16'],
                        help='Model variant')
    parser.add_argument('--epochs', type=int, default=300, help='Number of pretraining epochs')
    parser.add_argument('--batch_size', type=int, default=2048, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate')
    parser.add_argument('--warmup_epochs', type=int, default=15, help='Warmup epochs')
    parser.add_argument('--weight_decay_start', type=float, default=0.04, help='Initial weight decay')
    parser.add_argument('--weight_decay_end', type=float, default=0.4, help='Final weight decay')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--save_freq', type=int, default=50, help='Checkpoint save frequency')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--start_epoch', type=int, default=0, help='Start epoch')
    
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()




# # Pretrain
# python -m ijepa.train --data_path /path/to/images --variant b16 --epochs 300 --batch_size 2048
# # Linear evaluation
# python -m ijepa.eval --mode linear_eval --checkpoint final_model.pt --data_path /path/to/imagenet
# # Low-shot fine-tuning
# python -m ijepa.eval --mode lowshot --variant l16 --lowshot_path /path/to/1pct_imagenet