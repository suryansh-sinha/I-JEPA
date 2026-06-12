import torch
import torch.nn as nn
from functools import partial
from einops import rearrange
import math


class PatchEmbed(nn.Module):
    def  __init__(self, img_size = 224, patch_size = 16, in_chans = 3, embed_dim = 1024):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size = patch_size, stride = patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        return x
    
class MLP(nn.Module):
    def __init__(self, in_features, hidden_features = None, out_features = None, act_layer = nn.GELU, drop = 0):
        super().__init__()
        out_features = out_features or in_features
        hidden_feautures = hidden_features or in_features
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
    

class Attention(nn.Module):

    def __init__(self, dim, num_heads = 8, qkv_bias = True, attn_drop = 0, proj_drop = 0):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias = qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim = -1)
        attn = attn.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x
    
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio = 4, qkv_bias = True, drop = 0, attn_drop = 0, drop_path = 0, norm_layer = nn.LayerNorm, act_layer = nn.GELU):

        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads = num_heads, qkv_bias = qkv_bias, attn_drop = attn_drop, proj_drop = drop)
        self.drop_path = nn.Dropout(drop_path) if drop_path > 0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features = dim, hidden_features = mlp_hidden_dim, act_layer=act_layer, drop = drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
    
class VisionTransformer(nn.Module):
    def __init__(self, img_size = 224, patch_size = 16, in_chans = 3, num_classes = 1000, embed_dim = 768, depth = 12,num_heads = 12, mlp_ratio = 4, qkv_bias = True, drop_rate = 0, attn_drop_rate = 0, drop_path_rate = 0, norm_layer = nn.LayerNorm, use_cls_token = False):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.num_tokens = 1 if use_cls_token else 0
        self.use_cls_token = use_cls_token


        self.patch_embed = PatchEmbed(img_size = img_size, patch_size= patch_size, in_chans = in_chans, embed_dim = embed_dim)

        num_patches = self.patch_embed.num_patches  # stores total number of image patches

        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        else:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))

        self.pos_drop = nn.Dropout(p = drop_rate) # This applies dropout after adding positional embeddings.

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(
                dim = embed_dim, num_heads = num_heads, mlp_ratio = mlp_ratio, qkv_bias = qkv_bias, drop = drop_rate, attn_drop = attn_drop_rate, drop_path = dpr[i], norm_layer = norm_layer
            )
            for i in range(depth)
        ])

        self.norm = norm_layer(embed_dim) # normalizes each token feature vector of size 768.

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