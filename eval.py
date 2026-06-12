import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import argparse
from pathlib import Path
import os

from model import build_ijepa, IJEPA
from optimizer import IJEPAEvaluator


class ImageClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = Path(root_dir) / split
        self.transform = transform
        self.samples = []
        self.classes = []
        
        if self.root_dir.exists():
            self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
            
            for class_name in self.classes:
                class_dir = self.root_dir / class_name
                for img_path in class_dir.glob('*.*'):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                        self.samples.append((str(img_path), self.class_to_idx[class_name]))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        from PIL import Image
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def linear_evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    model = build_ijepa(variant=args.variant)
    
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
    elif args.target_encoder_path:
        target_state = torch.load(args.target_encoder_path, map_location=device)
        model.target_encoder.load_state_dict(target_state)
    
    model = model.to(device)
    
    if args.use_target_encoder:
        encoder = model.target_encoder
    else:
        encoder = model.context_encoder
    
    encoder.eval()
    
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    if args.data_path:
        train_dataset = ImageClassificationDataset(args.data_path, split='train', transform=train_transform)
        val_dataset = ImageClassificationDataset(args.data_path, split='val', transform=val_transform)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    else:
        print('No data path provided. Using synthetic data for demonstration.')
        train_loader = None
        val_loader = None
    
    evaluator = IJEPAEvaluator(model=encoder, device=device)
    
    if train_loader and val_loader:
        print(f'Training linear probe on {len(train_dataset)} samples...')
        linear_head = evaluator.linear_evaluate(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device
        )
    else:
        print('No data loaded. Model ready for evaluation.')
        return encoder
    
    return linear_head


def finetune_ijepa(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = build_ijepa(variant=args.variant)
    
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model'])
    
    model = model.to(device)
    
    if args.finetune_full:
        print('Fine-tuning on full ImageNet...')
        finetune_full_imagenet(model, device, args)
    else:
        print('Low-shot fine-tuning...')
        finetune_lowshot(model, device, args)


def finetune_full_imagenet(model, device, args):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = ImageClassificationDataset(args.data_path, split='train', transform=train_transform)
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    
    num_classes = len(dataset.classes) if hasattr(dataset, 'classes') else 1000
    
    head = nn.Linear(model.embed_dim, num_classes).to(device)
    
    model.context_encoder = nn.DataParallel(model.context_encoder) if torch.cuda.device_count() > 1 else model.context_encoder
    
    optimizer = torch.optim.AdamW([
        {'params': model.context_encoder.parameters(), 'lr': 1e-4},
        {'params': head.parameters(), 'lr': 1e-4 * 10}
    ], weight_decay=0.04)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    for epoch in range(50):
        model.context_encoder.train()
        head.train()
        
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            features = model.context_encoder.patch_embed(images)
            features = features + model.context_encoder.pos_embed
            
            for blk in model.context_encoder.blocks:
                features = blk(features)
            
            features = model.context_encoder.norm(features).mean(dim=1)
            
            outputs = head(features)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        scheduler.step()
        
        accuracy = 100. * correct / total
        print(f'Epoch {epoch+1}/50 | Loss: {total_loss/len(train_loader):.4f} | Acc: {accuracy:.2f}%')


def finetune_lowshot(model, device, args):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandAugment(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    from torchvision.datasets import ImageFolder
    
    if args.lowshot_path:
        train_dataset = ImageFolder(args.lowshot_path + '/train', transform=train_transform)
        val_dataset = ImageFolder(args.lowshot_path + '/val', transform=transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]))
    else:
        print('No lowshot path provided.')
        return
    
    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False, num_workers=4)
    
    head = nn.Linear(model.embed_dim, len(train_dataset.classes)).to(device)
    
    layer_decay = 0.75
    
    optimizer = torch.optim.AdamW([
        {'params': model.context_encoder.parameters(), 'lr': 3e-5, 'weight_decay': 5e-2},
        {'params': head.parameters(), 'lr': 3e-5, 'weight_decay': 5e-2}
    ])
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    for epoch in range(50):
        model.context_encoder.eval()
        head.train()
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            with torch.no_grad():
                features = model.context_encoder.forward_features(images)
            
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
                features = model.context_encoder.forward_features(images)
                outputs = head(features)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        print(f'Epoch {epoch+1}/50 | Low-shot Acc: {100.*correct/total:.2f}%')


def main():
    parser = argparse.ArgumentParser(description='I-JEPA Evaluation')
    parser.add_argument('--mode', type=str, default='linear_eval', 
                        choices=['linear_eval', 'finetune', 'lowshot'],
                        help='Evaluation mode')
    parser.add_argument('--data_path', type=str, default=None, help='Path to dataset')
    parser.add_argument('--lowshot_path', type=str, default=None, help='Path to low-shot dataset')
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint path')
    parser.add_argument('--target_encoder_path', type=str, default=None, help='Target encoder checkpoint')
    parser.add_argument('--variant', type=str, default='b16', choices=['b16', 'l16', 'h16', 'h14', 'g16'])
    parser.add_argument('--epochs', type=int, default=100, help='Number of evaluation epochs')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='Weight decay')
    parser.add_argument('--use_target_encoder', action='store_true', help='Use target encoder for evaluation')
    parser.add_argument('--finetune_full', action='store_true', help='Fine-tune on full ImageNet')
    
    args = parser.parse_args()
    
    if args.mode == 'linear_eval':
        linear_evaluate(args)
    elif args.mode == 'finetune':
        finetune_ijepa(args)
    elif args.mode == 'lowshot':
        finetune_lowshot(None, torch.device('cuda'), args)


if __name__ == '__main__':
    main()