import torch
import torch.nn as nn
import torch.nn.functional as F


# 论文题目：Conv2Former: A Simple Transformer-Style ConvNet for Visual Recognition
# 中文题目：Conv2Former: 一种简单的视觉识别用的Transformer风格卷积网络
# 论文链接：https://arxiv.org/pdf/2211.11943
# 官方github：https://github.com/HVision-NKU/Conv2Former
# 所属机构：天津南开大学计算机科学学院，字节跳动（新加坡）
# 代码整理与微调：微信公众号《AI缝合术》
# 全部即插即用模块代码：https://github.com/AIFengheshu/Plug-play-modules

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""

    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)


class ConvModulationBlock(nn.Module):
    """
    微调后的完整 Conv2Former Block
    包含：卷积调制模块(Convolutional Modulation) + 前馈网络(FFN) + 残差连接
    """

    def __init__(self, dim, kernel_size=11, mlp_ratio=4.0, drop_path=0.,
                 norm_layer=LayerNorm, act_layer=nn.GELU, use_layer_scale=False, init_values=1e-6):
        super().__init__()

        # ----------------------
        # 第一部分：卷积调制 (Spatial)
        # ----------------------
        self.norm1 = norm_layer(dim, eps=1e-6, data_format="channels_first")

        # 这里对应论文中的 A (Attention weights via DConv)
        self.att = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            act_layer(),
            nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        )
        # 这里对应论文中的 V (Value)
        self.v = nn.Conv2d(dim, dim, 1)
        # 输出投影
        self.proj = nn.Conv2d(dim, dim, 1)

        # ----------------------
        # 第二部分：前馈网络 (Channel)
        # ----------------------
        self.norm2 = norm_layer(dim, eps=1e-6, data_format="channels_first")
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, mlp_hidden_dim, 1),
            act_layer(),
            nn.Conv2d(mlp_hidden_dim, dim, 1)
        )

        # ----------------------
        # 额外结构
        # ----------------------
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # Layer Scale (来自 ConvNeXt/DeepViT，可选)
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.gamma1 = nn.Parameter(init_values * torch.ones(dim), requires_grad=True)
            self.gamma2 = nn.Parameter(init_values * torch.ones(dim), requires_grad=True)
        else:
            self.gamma1 = None
            self.gamma2 = None

    def forward(self, x):
        input = x

        # ----------------------
        # 卷积调制 Shortcut
        # ----------------------
        x = self.norm1(x)
        att_out = self.att(x) * self.v(x)
        att_out = self.proj(att_out)

        if self.use_layer_scale:
            # Layer Scale 应用在通道维度 (channels_first)
            att_out = self.gamma1[:, None, None] * att_out

        x = input + self.drop_path(att_out)

        # ----------------------
        # FFN Shortcut
        # ----------------------
        input = x
        x = self.norm2(x)
        x = self.mlp(x)

        if self.use_layer_scale:
            x = self.gamma2[:, None, None] * x

        x = input + self.drop_path(x)

        return x


if __name__ == "__main__":
    # 将模块移动到 GPU（如果可用）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 创建测试输入张量 (batch_size, channels, height, width)
    x = torch.randn(1, 64, 64, 64).to(device)

    # 初始化微调后的完整 Block
    # kernel_size 建议 7, 11, 21
    # use_layer_scale 可以在深层网络中开启
    model = ConvModulationBlock(dim=64, kernel_size=11, mlp_ratio=4.0, drop_path=0.1, use_layer_scale=True)

    print(model)

    model = model.to(device)

    # 前向传播
    output = model(x)

    # 打印输入和输出张量的形状
    print("输入张量形状:", x.shape)
    print("输出张量形状:", output.shape)
    print("测试通过！输入输出尺寸一致，可直接插入现有 Backbone。")