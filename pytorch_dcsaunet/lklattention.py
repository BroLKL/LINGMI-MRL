from typing import Optional, Sequence, Tuple, Union

import torch
# import xformers.ops as xops
from einops import rearrange
from torch import Tensor, nn
import torch
import torch.nn as nn
import torch.nn.functional as F
#
# class DilatedAttention(nn.Module):
#     """Implement dilated, scaled dot product attention with softmax.
#     Arguments
#     ---------
#         softmax_scale: The temperature to use for the softmax attention.
#                       (default: 1/sqrt(d_keys) where d_keys is computed at
#                       runtime)
#         attention_dropout: The dropout rate to apply to the attention
#                            (default: 0.0)
#     """
#
#     def __init__(
#         self,
#         segment_lengths: Sequence[int],
#         dilation_rates: Sequence[int],
#         softmax_scale: Optional[float] = None,
#         attention_dropout: float = 0.0,
#         op: Optional[xops.AttentionOp] = None,
#     ):
#         super().__init__()
#         if len(segment_lengths) != len(dilation_rates):
#             raise ValueError(
#                 "segment_lengths and dilation_rates must have the same length"
#             )
#
#         self.segment_lengths = segment_lengths
#         self.dilation_rates = dilation_rates
#         self.softmax_scale = softmax_scale
#         self.dropout_p = attention_dropout
#         self.op = op
#
#     def forward(
#         self, query: Tensor, key: Tensor, value: Tensor, is_causal: bool = False
#     ) -> Tensor:
#         # Notation:
#         #   b - batch size
#         #   n - sequence length
#         #   h - number of heads
#         #   d - embedding dimension
#         #   s - segment length
#         #   r - dilation rate
#         #   g - group size (i.e. number of heads per segment length)
#         #
#         # Input shape of query, key, value: (b, n, h, d)
#         b, _, h, _ = query.shape
#         out = torch.zeros_like(query)
#
#         # *** NOTE ***
#         # The original paper does not describe how to handle the case where
#         #   h % len(self.segment_lengths) != 0
#         #
#         # In my first implementation, I naively assumed (and asserted) that
#         # 'h % len(self.segment_lengths) == 0', so that I could evenly distribute
#         # the heads between the different segment lengths. However, it was not
#         # possible to reproduce the LongNet hyperparameters with that restriction:
#         #   h=12, segment_lengths=[2048, 4096, 8192, 16384, 32768]
#         #   h % len(segment_lengths) == 2
#         #
#         # For that reason, I have removed the assertion, and instead grouped the heads
#         # into (potentially) unequally sized groups.  If not perfectly divisible, then
#         # the first few groups will have an extraattention head.
#         num_groups = len(self.dilation_rates)
#         group_sizes = [h // num_groups] * num_groups
#         for i in range(h % num_groups):
#             group_sizes[i] += 1
#
#         for i, (g, r, s) in enumerate(
#             zip(group_sizes, self.dilation_rates, self.segment_lengths)
#         ):
#             # Split the input sequences into segments of length 'self.segment_length'
#             q = rearrange(query, "b (n s) h d -> b n s h d", s=s)
#             k = rearrange(key, "b (n s) h d -> b n s h d", s=s)
#             v = rearrange(value, "b (n s) h d -> b n s h d", s=s)
#             # Apply dilation and segment offset
#             offset = i % r
#             hmin = i * g
#             hmax = (i + 1) * g
#             q = q[:, :, offset::r, hmin:hmax, :]
#             k = k[:, :, offset::r, hmin:hmax, :]
#             v = v[:, :, offset::r, hmin:hmax, :]
#             # Fold all 'n' segments into the batch dimension
#             q = rearrange(q, "b n s h d -> (b n) s h d")
#             k = rearrange(k, "b n s h d -> (b n) s h d")
#             v = rearrange(v, "b n s h d -> (b n) s h d")
#
#             # Apply memory efficient attention
#             # NOTE: If flash attention is correctly installed, then this will also
#             # automatically use the flash attention implementation.
#             attn_bias = xops.LowerTriangularMask() if is_causal else None
#             x = xops.memory_efficient_attention(
#                 query=q, key=k, value=v, op=self.op, attn_bias=attn_bias
#             )
#             # Unfold 'n' segments back out of the batch dimension.
#             x = rearrange(x, "(b n) s h d -> b n s h d", b=b)
#             # Normalize attention outputs across the sequence length dimension. This
#             # is necessary because the attention outputs from each dilation rate /
#             # segment length are summed together.
#             x = x / x.sum(dim=(1, 2), keepdim=True)
#
#             # Gather the attention outputs from each dilation rate / segment length.
#             out = rearrange(out, "b (n s) h d -> b n s h d", s=s)
#             out[:, :, offset::r, hmin:hmax, :] += x
#             out = rearrange(out, "b n s h d -> b (n s) h d", s=s)
#
#         # We have already normalized each attention output across the sequence length.
#         # Now, normalize across all attention outputs by dividing by the number of
#         # attention groups.  See: https://arxiv.org/pdf/2307.02486.pdf, Eq. 10
#         return out / num_groups
#
#
# class MultiheadDilatedAttention(nn.Module):
#     def __init__(
#         self,
#         embed_dim: int,
#         num_heads: int,
#         dilation_rates: Sequence[int],
#         segment_lengths: Sequence[int],
#         dropout: float = 0.0,
#         bias: bool = True,
#         layer_norm: bool = True,
#         layer_norm_eps: float = 1e-5,
#         gamma_init: float = 1.0,
#         device: Optional[Union[torch.device, str]] = None,
#         dtype: Optional[torch.dtype] = None,
#         op: Optional[xops.AttentionOp] = None,
#     ):
#         super().__init__()
#         self.num_heads = num_heads
#         self.layer_norm = layer_norm
#         self.gamma_init = gamma_init
#
#         if not embed_dim % self.num_heads == 0:
#             raise ValueError(
#                 f"embed_dim ({embed_dim}) must be divisible by "
#                 f"num_heads ({num_heads})"
#             )
#         num_dilations = len(dilation_rates)
#         num_segments = len(segment_lengths)
#         if num_dilations != num_segments:
#             raise ValueError(
#                 f"len(dilation_rates) ({num_dilations}) must be equal to "
#                 f"len(segment_lengths) ({num_segments})"
#             )
#         head_dim = embed_dim // num_heads
#         if not head_dim % 8 == 0:
#             raise ValueError(
#                 f"head_dim (embed_dim / num_heads = {head_dim}) must be divisible by 8"
#             )
#         if not head_dim <= 128:
#             raise ValueError(
#                 f"head_dim (embed_dim / num_heads = {head_dim}) must be <= 128"
#             )
#
#         self.q_proj = nn.Linear(
#             embed_dim, embed_dim, bias=bias, device=device, dtype=dtype
#         )
#         self.k_proj = nn.Linear(
#             embed_dim, embed_dim, bias=bias, device=device, dtype=dtype
#         )
#         self.v_proj = nn.Linear(
#             embed_dim, embed_dim, bias=bias, device=device, dtype=dtype
#         )
#         self.attention = DilatedAttention(
#             segment_lengths=segment_lengths,
#             dilation_rates=dilation_rates,
#             attention_dropout=dropout,
#             op=op,
#         )
#         self.norm: Optional[nn.LayerNorm] = None
#         if layer_norm:
#             self.norm = nn.LayerNorm(
#                 embed_dim, eps=layer_norm_eps, device=device, dtype=dtype
#             )
#         self.out_proj = nn.Linear(
#             embed_dim, embed_dim, bias=bias, device=device, dtype=dtype
#         )
#
#         self._reset_parameters()
#
#     def _reset_parameters(self):
#         nn.init.xavier_normal_(self.q_proj.weight)
#         if self.q_proj.bias is not None:
#             nn.init.constant_(self.q_proj.bias, 0)
#         nn.init.xavier_normal_(self.k_proj.weight)
#         if self.k_proj.bias is not None:
#             nn.init.constant_(self.k_proj.bias, 0)
#
#         # NOTE: We follow the initialization strategy from MAGNETO.  See:
#         # https://arxiv.org/pdf/2210.06423.pdf, Fig. 2
#         # Gain (self.gamma_init) should be provided as a keyword argument when
#         # initializing the larger Transformer model, since it requires knowledge
#         # of the number of encoder/decoder layers in the model.
#
#         nn.init.xavier_normal_(self.v_proj.weight, gain=self.gamma_init)
#         if self.v_proj.bias is not None:
#             nn.init.constant_(self.v_proj.bias, 0)
#         nn.init.xavier_normal_(self.out_proj.weight, gain=self.gamma_init)
#         if self.out_proj.bias is not None:
#             nn.init.constant_(self.out_proj.bias, 0)
#
#     def forward(
#         self, query: Tensor, key: Tensor, value: Tensor, is_causal: bool = False
#     ) -> Tuple[Tensor, None]:
#         # Notation:
#         #   b - batch size
#         #   n - sequence length
#         #   h - number of heads
#         #   d - embedding dimension
#         #
#         # Input shape: (b, n, d)
#         q = self.q_proj(query)
#         k = self.k_proj(key)
#         v = self.v_proj(value)
#
#         # Unfold 'd' dimension into 'h' separate attention heads.
#         q = rearrange(q, "b n (h d) -> b n h d", h=self.num_heads)
#         k = rearrange(k, "b n (h d) -> b n h d", h=self.num_heads)
#         v = rearrange(v, "b n (h d) -> b n h d", h=self.num_heads)
#         # Apply attention, then fold 'h' attention heads back into 'd'.
#         x = self.attention(q, k, v, is_causal=is_causal)
#         x = rearrange(x, "b n h d -> b n (h d)")
#
#         # NOTE: This is different from 'nn.MultiheadAttention'! The LongNet paper
#         # follows the MAGNETO architecture, which applies an extra layer norm
#         # before the linear output projection.  The cross-attention layer in the
#         # MAGNETO decoder does not include this layer norm, so users have the option
#         # to disable it (layer_norm=False).
#         if self.layer_norm:
#             assert self.norm is not None
#             x = self.norm(x)
#         # Linear projection on attention outputs.
#         x = self.out_proj(x)
#
#         return x, None
#
#



class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        """
        x: NHWC tensor
        """
        x = x.permute(0, 3, 1, 2)  # NCHW
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # NHWC

        return x


class Attention(nn.Module):
    """
    vanilla attention
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        """
        args:
            x: NHWC tensor
        return:
            NHWC tensor
        """
        _, H, W, _ = x.size()
        x = rearrange(x, 'n h w c -> n (h w) c')

        #######################################
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        #######################################

        x = rearrange(x, 'n (h w) c -> n h w c', h=H, w=W)
        return x


class AttentionLePE(nn.Module):
    """
    vanilla attention
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., side_dwconv=5):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.lepe = nn.Conv2d(dim, dim, kernel_size=side_dwconv, stride=1, padding=side_dwconv // 2,
                              groups=dim) if side_dwconv > 0 else \
            lambda x: torch.zeros_like(x)

    def forward(self, x):
        """
        args:
            x: NHWC tensor
        return:
            NHWC tensor
        """
        _, H, W, _ = x.size()
        x = rearrange(x, 'n h w c -> n (h w) c')

        #######################################
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        lepe = self.lepe(rearrange(x, 'n (h w) c -> n c h w', h=H, w=W))
        lepe = rearrange(lepe, 'n c h w -> n (h w) c')

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = x + lepe

        x = self.proj(x)
        x = self.proj_drop(x)
        #######################################

        x = rearrange(x, 'n (h w) c -> n h w c', h=H, w=W)
        return x


class nchwAttentionLePE(nn.Module):
    """
    Attention with LePE, takes nchw input
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.2, proj_drop=0., side_dwconv=5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim ** -0.5

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.proj_drop = nn.Dropout(proj_drop)
        self.lepe = nn.Conv2d(dim, dim, kernel_size=side_dwconv, stride=1, padding=side_dwconv // 2,
                              groups=dim) if side_dwconv > 0 else \
            lambda x: torch.zeros_like(x)

    def forward(self, x: torch.Tensor):
        """
        args:
            x: NCHW tensor
        return:
            NCHW tensor
        """
        B, C, H, W = x.size()
        q, k, v = self.qkv.forward(x).chunk(3, dim=1)  # B, C, H, W

        attn = q.view(B, self.num_heads, self.head_dim, H * W).transpose(-1, -2) @ \
               k.view(B, self.num_heads, self.head_dim, H * W)
        attn = torch.softmax(attn * self.scale, dim=-1)
        attn = self.attn_drop(attn)

        # (B, nhead, HW, HW) @ (B, nhead, HW, head_dim) -> (B, nhead, HW, head_dim)
        output: torch.Tensor = attn @ v.view(B, self.num_heads, self.head_dim, H * W).transpose(-1, -2)
        output = output.permute(0, 1, 3, 2).reshape(B, C, H, W)
        output = output + self.lepe(v)

        output = self.proj_drop(self.proj(output))

        return output


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1),
                        num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_s = torch.arange(self.window_size[0])
        coords_h = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_s, coords_h]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1

        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1

        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None, dw=None):
        B_, N, C = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        if dw is not None:
            x = x + dw
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MSABlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)

        self.attn = WindowAttention(
            dim, window_size=to_3tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)

    def forward(self, x, mask_matrix):

        B, H, W, C = x.shape

        assert H * W == self.input_resolution[0] * self.input_resolution[1], "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)

        # pad feature maps to multiples of window size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size

        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, Hp, Wp, _ = x.shape

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        dw = shifted_x.permute(0, 3, 1, 2).contiguous()
        dw = self.dwconv(dw)
        dw = dw.permute(0, 2, 3, 1).contiguous()
        dw = window_partition(dw, self.window_size)  # nW*B, window_size, window_size, C
        dw = dw.view(-1, self.window_size * self.window_size,
                     C)

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size,
                                   C)  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask, dw=dw)  # nW*B, window_size*window_size, C

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        # x = x.view(B,  H * W, C)
        x = shortcut + self.drop_path(x)

        return x


class AttentionLePE(nn.Module):
    """
    attention with LePE
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., side_dwconv=5):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.lepe = nn.Conv2d(dim, dim, kernel_size=side_dwconv, stride=1, padding=side_dwconv // 2,
                              groups=dim) if side_dwconv > 0 else \
            lambda x: torch.zeros_like(x)

    def forward(self, x):
        """
        args:
            x: NHWC tensor
        return:
            NHWC tensor
        """
        _, _, H, W = x.size()
        x = rearrange(x, 'n c h w -> n (h w) c')

        #######################################
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        lepe = self.lepe(rearrange(x, 'n (h w) c -> n c h w', h=H, w=W))
        lepe = rearrange(lepe, 'n c h w -> n (h w) c')

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = x + lepe

        x = self.proj(x)
        x = self.proj_drop(x)
        #######################################

        x = rearrange(x, 'n (h w) c -> n h w c', h=H, w=W)
        return x
ACT_SPEC = {
    'relu': F.relu,
    'sigmoid': F.sigmoid,
    # 添加更多的激活函数...
}

TRT_ACT_SPEC = {
    'relu': F.relu,
    'sigmoid': F.sigmoid,
    # 添加更多的TensorRT激活函数...
}

def get_act_fn(act=None, trt=False):
    assert act is None or isinstance(act, (
        str, dict)), 'name of activation should be str, dict or None'
    if not act:
        return identity

    if isinstance(act, dict):
        name = act['name']
        act.pop('name')
        kwargs = act
    else:
        name = act
        kwargs = dict()

    if trt and name in TRT_ACT_SPEC:
        fn = TRT_ACT_SPEC[name]
    elif name in ACT_SPEC:
        fn = ACT_SPEC[name]
    else:
        fn = getattr(F, name)

    return lambda x: fn(x, **kwargs)


# class EffectiveSELayer(nn.Module):
#     """ Effective Squeeze-Excitation
#     From `CenterMask : Real-Time Anchor-Free Instance Segmentation` - https://arxiv.org/abs/1911.06667
#     """
#
#     def __init__(self, channels, act='hardsigmoid'):
#         super(EffectiveSELayer, self).__init__()
#         self.fc = nn.Conv2d(channels, channels, kernel_size=1, padding=0)
#         self.act = get_act_fn(act) if act is None or isinstance(act, (
#             str, dict)) else act
#
#     def forward(self, x):
#         x_se = x.mean((2, 3), keepdim=True)
#         x_se = self.fc(x_se)
#         return x * self.act(x_se)

class EffectiveSELayer(nn.Module):
    """ Effective Squeeze-Excitation
    From `CenterMask : Real-Time Anchor-Free Instance Segmentation` - https://arxiv.org/abs/1911.06667
    """

    def __init__(self, channels, act='hardsigmoid'):
        super(EffectiveSELayer, self).__init__()
        self.fc = nn.Linear(channels, channels)  # 将Conv2d替换为Linear
        self.act = get_act_fn(act) if act is None or isinstance(act, (
            str, dict)) else act

    def forward(self, x):
        b, c, _, _ = x.size()
        x_se = x.mean((2, 3), keepdim=True)
        x_se = x_se.view(b, c)  # 展平张量
        x_se = self.fc(x_se)
        return x * self.act(x_se.unsqueeze(-1).unsqueeze(-1))  # 为了与原始输入对齐，我们需要增加两个维度
