import torch
import torch.nn as nn
from functools import partial
from einops import rearrange
import math

class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=1024):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = rearrange(x, 'b c h w -> b (h w) c')  # this converts [B, 1024, 14, 14] to [B, 196, 1024]
        return x 

# in this function image of size 224x244, takes 16x16 no overlapping patches and converts each patch into a 1024 dimensional vector. 224x224 image will be converted into 14x14 patches, each patch is 16x16, and each patch is projected to a 1024 dimensional vector. So the output will be [B, 196, 1024] where 196 is the number of patches (14x14) and 1024 is the embedding dimension for each patch.

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads  # head_dim = 1024 / 8 = 128
        self.scale = self.head_dim ** -0.5  # this means 1/root(128) which is done to stabilize the attention training. without scaling, the attention score becomes very large and breaks the softmax behaviors

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)  # (1024*3) = 3072 = 1024(Q) + 1024(K) + 1024(V)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape # B is batch size, N is number of tokens (patches), C is embedding dimension [32, 196, 1024]
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4) #[2, 196, 1024] ->[2, 196, 3072] also [2, 196, 3072] -> [2, 196, 3, 8, 128]  where 3-> Q,K,V, 8 -> attention heads, 128 -> dimension per head
        q, k, v = qkv.unbind(0) # q.shape = [2, 8, 196, 128], k.shape = [2, 8, 196, 128], v.shape = [2, 8, 196, 128]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # Scaled Dot-Product Attention
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., 
                drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = nn.Dropout(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class VisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 use_cls_token=False):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.num_tokens = 1 if use_cls_token else 0
        self.use_cls_token = use_cls_token
        
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, 
                                       in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        else:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                  drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)
        
        if use_cls_token:
            self.head = nn.Linear(embed_dim, num_classes)
        else:
            self.head = nn.Identity()

        self._init_weights()

    def _init_weights(self):
        import math
        if self.use_cls_token:
            nn.init.normal_(self.cls_token, std=1e-6)
        nn.init.normal_(self.pos_embed, std=0.02)
        self.apply(self._init_module)

    def _init_module(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, mask=None):
        x = self.patch_embed(x)
        
        if mask is not None:
            x = x[mask]
        
        x = x + self.pos_embed
        
        if self.use_cls_token and mask is not None:
            cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)
        
        x = self.pos_drop(x)
        
        for blk in self.blocks:
            x = blk(x)
            
        x = self.norm(x)
        
        if not self.use_cls_token:
            x = x.mean(dim=1)
        
        return x


class PredictorViT(nn.Module):
    def __init__(self, embed_dim=768, depth=6, num_heads=12, mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.embed_dim = embed_dim
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                  drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x


class IJEPA(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4., qkv_bias=True,
                 predictor_embed_dim=384, predictor_depth=6,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., use_cls_token=False):
        super().__init__()
        
        self.context_encoder = VisionTransformer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, num_classes=num_classes,
            embed_dim=embed_dim, depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias, drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate, use_cls_token=False
        )
        
        self.target_encoder = VisionTransformer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, num_classes=num_classes,
            embed_dim=embed_dim, depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias, drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate, use_cls_token=False
        )
        
        self.predictor = PredictorViT(
            embed_dim=predictor_embed_dim, depth=predictor_depth, num_heads=num_heads,
            mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate, drop_path_rate=drop_path_rate
        )
        
        self.predictor_input_proj = nn.Linear(embed_dim, predictor_embed_dim)
        self.predictor_output_proj = nn.Linear(predictor_embed_dim, embed_dim)
        
        for param in self.target_encoder.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update_target_encoder(self, momentum):
        for param_q, param_k in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.mul_(momentum).add_(param_q.data, alpha=1 - momentum)

    def forward(self, x, target_masks=None, context_mask=None, return_features=False):
        B = x.shape[0]
        num_patches = self.context_encoder.patch_embed.num_patches
        
        target_mask = torch.zeros(B, num_patches, dtype=torch.bool, device=x.device)
        for i, t_masks in enumerate(target_masks):
            merged_masks = []
            for m in t_masks:
                if torch.is_tensor(m):
                    merged_masks.append(m.flatten())
                else:
                    merged_masks.append(torch.tensor(m, dtype=torch.long, device=x.device).flatten())
            merged_masks = torch.cat(merged_masks).long()
            target_mask[i, merged_masks] = True
        
        context_mask_bool = torch.zeros(B, num_patches, dtype=torch.bool, device=x.device)
        for i, c_mask in enumerate(context_mask):
            context_mask_bool[i, c_mask] = True
        
        with torch.no_grad():
            target_patches = self.target_encoder.patch_embed(x)
            target_patches = target_patches + self.target_encoder.pos_embed
            for blk in self.target_encoder.blocks:
                target_patches = blk(target_patches)
            target_patches = self.target_encoder.norm(target_patches)
            target_tokens = target_patches[target_mask].reshape(B, -1, target_patches.shape[-1])
        
        context_patches = self.context_encoder.patch_embed(x)
        context_patches = context_patches + self.context_encoder.pos_embed
        
        context_patches_masked = []
        for i in range(B):
            masked_indices = ~context_mask_bool[i]
            kept_patches = context_patches[i, masked_indices]
            context_patches_masked.append(kept_patches)
        
        max_len = max(p.shape[0] for p in context_patches_masked)
        padded_context = torch.zeros(B, max_len, context_patches.shape[-1], device=x.device)
        padding_mask = torch.ones(B, max_len, dtype=torch.bool, device=x.device)
        
        for i, patches in enumerate(context_patches_masked):
            padded_context[i, :patches.shape[0]] = patches
            padding_mask[i, :patches.shape[0]] = False
        
        for blk in self.context_encoder.blocks:
            padded_context = blk(padded_context)
        context_output = self.context_encoder.norm(padded_context)
        
        context_context = self.predictor_input_proj(context_output)
        context_context = self.predictor(context_context)
        context_context = self.predictor_output_proj(context_context)
        
        target_mask_indices = target_mask.sum(dim=1).long()
        predicted_tokens = []
        for i in range(B):
            n_tokens = target_mask_indices[i].item()
            predicted_tokens.append(context_context[i, :n_tokens])
        
        predictions = torch.cat(predicted_tokens, dim=0)
        targets = target_tokens.reshape(-1, target_tokens.shape[-1])
        
        loss = nn.functional.mse_loss(predictions, targets)
        
        if return_features:
            with torch.no_grad():
                full_context = self.context_encoder.patch_embed(x)
                full_context = full_context + self.context_encoder.pos_embed
                for blk in self.context_encoder.blocks:
                    full_context = blk(full_context)
                full_context = self.context_encoder.norm(full_context)
                features = full_context.mean(dim=1)
            return loss, features
        
        return loss


def build_ijepa(variant='b16', pretrained=False, checkpoint_path=None, use_cls_token=False):
    configs = {
        'b16': {'embed_dim': 768, 'depth': 12, 'num_heads': 12, 'patch_size': 16, 'predictor_depth': 6, 'predictor_embed_dim': 384},
        'l16': {'embed_dim': 1024, 'depth': 24, 'num_heads': 16, 'patch_size': 16, 'predictor_depth': 12, 'predictor_embed_dim': 384},
        'h16': {'embed_dim': 1280, 'depth': 32, 'num_heads': 16, 'patch_size': 16, 'predictor_depth': 12, 'predictor_embed_dim': 384},
        'h14': {'embed_dim': 1280, 'depth': 32, 'num_heads': 16, 'patch_size': 14, 'predictor_depth': 12, 'predictor_embed_dim': 384},
        'g16': {'embed_dim': 1408, 'depth': 40, 'num_heads': 16, 'patch_size': 16, 'predictor_depth': 16, 'predictor_embed_dim': 384},
    }
    
    config = configs[variant]
    
    model = IJEPA(
        img_size=224,
        patch_size=config['patch_size'],
        embed_dim=config['embed_dim'],
        depth=config['depth'],
        num_heads=config['num_heads'],
        predictor_embed_dim=config['predictor_embed_dim'],
        predictor_depth=config['predictor_depth'],
        use_cls_token=use_cls_token
    )
    
    if pretrained and checkpoint_path:
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
    
    return model