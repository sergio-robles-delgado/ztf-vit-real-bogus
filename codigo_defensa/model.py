# ==============================================================================
# NOTA RÁPIDA (COPIA DE CONSULTA — original en: ztf/model.py)
# Qué hace: Implementa desde cero la arquitectura neuronal central: CompactViT
#           (395,713 parámetros con la configuración por defecto).
# Flujo de tensores en CompactViT.forward():
#   - Entrada: (B, 3, 63, 63) -> Conv2d(3, 96, kernel=7, stride=7) -> 81 parches
#     sin solapamiento (B, 81, 96). Valida image_size % patch_size == 0.
#   - Antepone token CLS + embedding posicional aprendido -> (B, 82, 96).
#   - Pasa por 4 bloques Block pre-LayerNorm: Attention (4 cabezas de dim 24 con
#     scaled_dot_product_attention) + MLP (96 -> 288 -> 96, GELU) y residuales.
#   - Salida: head(norm(x[:, 0])) -> un logit por candidato (sin sigmoid aquí).
# ==============================================================================

"""ViT compacto desde cero: parches, CLS, posición, atención y MLP pre-norm."""
import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads:
            raise ValueError('dim debe ser divisible entre heads')
        self.heads, self.head_dim, self.dropout = heads, dim//heads, dropout
        self.qkv = nn.Linear(dim, 3*dim)
        self.projection = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.)
        return self.projection(attended.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = Attention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim*mlp_ratio), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(dim*mlp_ratio, dim), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class CompactViT(nn.Module):
    def __init__(self, image_size=63, patch_size=7, channels=3, dim=96, depth=4, heads=4, mlp_ratio=3, dropout=.1):
        super().__init__()
        if image_size % patch_size:
            raise ValueError('No se permite perder bordes: image_size debe ser divisible entre patch_size')
        self.image_size = image_size
        self.config = dict(image_size=image_size, patch_size=patch_size, channels=channels, dim=dim,
                           depth=depth, heads=heads, mlp_ratio=mlp_ratio, dropout=dropout)
        self.patch_embedding = nn.Conv2d(channels, dim, kernel_size=patch_size, stride=patch_size)
        n = (image_size//patch_size)**2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.position = nn.Parameter(torch.zeros(1, n+1, dim))
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*(Block(dim, heads, mlp_ratio, dropout) for _ in range(depth)))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)
        nn.init.trunc_normal_(self.cls, std=.02)
        nn.init.trunc_normal_(self.position, std=.02)

    def forward(self, x):
        if x.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f'Entrada incompatible: {x.shape}')
        patches = self.patch_embedding(x).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls.expand(len(x), -1, -1), patches), dim=1)
        x = self.blocks(self.dropout(x + self.position))
        return self.head(self.norm(x[:, 0])).squeeze(-1)  # Un logit; sigmoid solo al inferir.
