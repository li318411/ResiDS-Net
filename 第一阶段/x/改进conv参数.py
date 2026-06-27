import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_, DropPath
from timm.models.registry import register_model

# ========== 导入参数量/连接数（FLOPs）计算工具 ==========
from thop import profile, clever_format


# ======================== 1. FUSEChannelAttention 模块定义 ========================
class FUSEChannelAttention(nn.Module):
    def __init__(self, channels, reduction=4, lf_ratio=0.25, eps=1e-6):
        super().__init__()
        self.C = channels
        self.r = max(1, reduction)
        self.lf_ratio = lf_ratio
        self.eps = eps

        # 可学习的 per-channel 权重和偏置
        self.per_channel_weight = nn.Parameter(torch.full((channels, 4), 0.25))
        self.per_channel_bias = nn.Parameter(torch.zeros(channels))

        # 低秩跨通道混合MLP
        hidden = max(1, channels // self.r)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True)
        )

        # 温度门控参数
        self.tau_proj = nn.Linear(1, 1, bias=True)
        nn.init.constant_(self.tau_proj.weight, 1.0)
        nn.init.constant_(self.tau_proj.bias, 0.0)

    def _spatial_stats(self, x):
        mean = x.mean(dim=(2, 3))
        var = (x - mean[:, :, None, None]).pow(2).mean(dim=(2, 3))
        std = (var + self.eps).sqrt()
        return mean, std

    def _freq_stats(self, x):
        B, C, H, W = x.shape
        Xf = torch.fft.rfft2(x, norm='ortho')
        mag = Xf.abs()

        k = max(3, int(min(H, W) * self.lf_ratio))
        kh = min(H, k)
        kw = min(W // 2 + 1, k)

        lfe = mag[:, :, :kh, :kw].mean(dim=(2, 3))
        all_e = mag.mean(dim=(2, 3))
        hfe = torch.clamp(all_e - lfe, min=0.0)
        return lfe, hfe

    def forward(self, x):
        B, C, H, W = x.shape

        # 多源挤压
        mean, std = self._spatial_stats(x)
        lfe, hfe = self._freq_stats(x)

        # 逐通道融合
        stats = torch.stack([mean, std, lfe, hfe], dim=-1)
        s_seed = (stats * self.per_channel_weight.unsqueeze(0)).sum(dim=-1) + self.per_channel_bias.unsqueeze(0)

        # 低秩跨通道混合
        logits = self.mlp(s_seed)

        # 温度门控
        g_uncert = std.mean(dim=1, keepdim=True)
        tau = nn.functional.softplus(self.tau_proj(g_uncert)) + 1e-3
        gates = torch.sigmoid(logits / tau)

        # 重加权
        y = x * gates[:, :, None, None]
        return y


# ======================== 2. ConvNeXt 基础模块定义 ========================
class LayerNorm(nn.Module):
    r""" LayerNorm支持channels_last/channels_first两种格式 """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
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


class Block(nn.Module):
    r""" ConvNeXt基础块 """

    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)  # 深度卷积
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # 1x1卷积（线性层实现）
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)),
                                  requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        x = input + self.drop_path(x)
        return x


# ======================== 3. 带FUSE的ConvNeXt完整模型 ========================
class ConvNeXtWithFUSE(nn.Module):
    r""" ConvNeXt + FUSEChannelAttention """

    def __init__(self, in_chans=3, num_classes=2,
                 depths=[3, 3, 27, 3], dims=[96, 192, 384, 768], drop_path_rate=0.2,
                 layer_scale_init_value=1e-6, head_init_scale=1., use_fuse=True):
        super().__init__()
        self.use_fuse = use_fuse

        # Stem层
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)

        # 下采样层（3个）
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        # 特征提取Stage（4个）
        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[Block(dim=dims[i], drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        # 归一化 + 分类头
        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
        self.head = nn.Linear(dims[-1], num_classes)

        # FUSE注意力模块
        if self.use_fuse:
            self.fuse = FUSEChannelAttention(channels=dims[-1], reduction=4, lf_ratio=0.25)

        # 初始化权重
        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        self.head.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)

        if self.use_fuse:
            x = self.fuse(x)

        return self.norm(x.mean([-2, -1]))

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


@register_model
def convnext_small_fuse(pretrained=False, num_classes=2, **kwargs):
    model = ConvNeXtWithFUSE(
        depths=[3, 3, 27, 3],
        dims=[96, 192, 384, 768],
        num_classes=num_classes,
        **kwargs
    )
    if pretrained:
        # 加载预训练权重（仅主干，不包含FUSE和分类头）
        checkpoint = torch.hub.load_state_dict_from_url(
            url="https://dl.fbaipublicfiles.com/convnext/convnext_small_1k_224_ema.pth",
            map_location="cpu"
        )
        state_dict = checkpoint["model"]
        del state_dict["head.weight"]
        del state_dict["head.bias"]
        model.load_state_dict(state_dict, strict=False)
        print("✅ 加载ConvNeXt-Small预训练权重（FUSE模块随机初始化）")
    return model


# ======================== 4. 核心功能1：计算参数（MB）和连接数（FLOPs） ========================
def calculate_model_params_flops(model, input_size=(3, 224, 224), device="cuda"):
    """
    计算模型核心参数（对标Matlab深度网络设计器）：
    1. 可训练参数量（个）
    2. 参数量存储大小（MB，float32精度）
    3. 浮点运算数（FLOPs）= Matlab中的"连接数"
    """
    model.eval()  # 评估模式，避免DropPath影响
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # 1. 计算可训练参数量
    params_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 转换为MB（float32：1参数=4字节；1MB=1024*1024字节）
    params_mb = params_num * 4 / (1024 * 1024)

    # 2. 计算FLOPs（连接数）
    input_tensor = torch.randn(1, *input_size).to(device)
    flops, _ = profile(model, inputs=(input_tensor,), verbose=False)
    flops_formatted = clever_format([flops], "%.2f")[0]

    # 打印结果
    print("=" * 80)
    print("📏 ConvNeXt-Small+FUSE 模型参数&连接数分析（对标Matlab）")
    print("=" * 80)
    print(f"1. 可训练参数量: {params_num:,} 个")
    print(f"2. 参数量存储大小: {params_mb:.2f} MB (float32精度)")
    print(f"3. 浮点运算数（连接数）: {flops_formatted} FLOPs")
    print("=" * 80 + "\n")

    return params_num, params_mb, flops_formatted


# ======================== 5. 核心功能2：解析模型层级结构（对标Matlab） ========================
def analyze_model_layers(model, input_size=(3, 224, 224)):
    """
    解析模型层级结构，输出：
    1. 各类层的数量统计（包含FUSE模块）
    2. 层与层的连接关系（执行路径）
    3. 关键层输入输出维度
    """
    # 扩展层统计（包含FUSE相关层）
    layer_stats = {
        "Conv2d（卷积层）": 0,
        "Linear（全连接层）": 0,
        "LayerNorm（归一化层）": 0,
        "GELU（激活层）": 0,
        "ReLU（激活层）": 0,
        "DropPath（随机深度层）": 0,
        "Sequential（组合层）": 0,
        "Identity（恒等层）": 0,
        "FUSEChannelAttention（注意力层）": 0,
        "总层数（基础层）": 0
    }

    # 递归遍历所有层
    def traverse_layers(module, parent_name="Root", depth=0):
        prefix = "  " * depth
        for name, sub_module in module.named_children():
            layer_type = sub_module.__class__.__name__

            # 更新统计
            if layer_type == "Conv2d":
                layer_stats["Conv2d（卷积层）"] += 1
            elif layer_type == "Linear":
                layer_stats["Linear（全连接层）"] += 1
            elif layer_type == "LayerNorm":
                layer_stats["LayerNorm（归一化层）"] += 1
            elif layer_type == "GELU":
                layer_stats["GELU（激活层）"] += 1
            elif layer_type == "ReLU":
                layer_stats["ReLU（激活层）"] += 1
            elif layer_type == "DropPath":
                layer_stats["DropPath（随机深度层）"] += 1
            elif layer_type == "Sequential":
                layer_stats["Sequential（组合层）"] += 1
            elif layer_type == "Identity":
                layer_stats["Identity（恒等层）"] += 1
            elif layer_type == "FUSEChannelAttention":
                layer_stats["FUSEChannelAttention（注意力层）"] += 1

            # 统计基础层（排除组合层）
            if layer_type not in ["Sequential", "ModuleList"]:
                layer_stats["总层数（基础层）"] += 1

            # 打印层级信息
            print(f"{prefix}[{layer_type}] {parent_name}.{name}")

            # 递归遍历子层
            if hasattr(sub_module, "named_children") and len(list(sub_module.named_children())) > 0:
                traverse_layers(sub_module, parent_name=f"{parent_name}.{name}", depth=depth + 1)

    # 第一步：打印层级结构
    print("=" * 80)
    print("📋 ConvNeXt-Small+FUSE 模型层级结构（对标Matlab深度网络设计器）")
    print("=" * 80)
    traverse_layers(model)

    # 第二步：打印层数量统计
    print("\n📊 各类层数量统计：")
    print("=" * 80)
    for key, value in layer_stats.items():
        print(f"{key}: {value}")

    # 第三步：验证关键层维度
    print("\n📐 关键层输入输出维度验证：")
    print("=" * 80)
    model.eval()
    input_tensor = torch.randn(1, *input_size)
    with torch.no_grad():
        # Stem层输出
        stem_out = model.downsample_layers[0](input_tensor)
        print(f"Stem层: (3,224,224) → {stem_out.shape}")

        # Stage4输出
        x = stem_out
        for i in range(1, 4):
            x = model.downsample_layers[i](x)
            x = model.stages[i](x)
        stage4_out = x
        print(f"Stage4层: {stage4_out.shape}")

        # FUSE模块输出
        if model.use_fuse:
            fuse_out = model.fuse(stage4_out)
            print(f"FUSE模块: {stage4_out.shape} → {fuse_out.shape}")

        # 最终输出
        final_out = model(input_tensor)
        print(f"模型最终输出: {final_out.shape}（二分类）")


# ======================== 6. 主函数：仅运行模型分析 ========================
if __name__ == "__main__":
    # 初始化模型（ConvNeXt-Small+FUSE，二分类，无训练）
    model = convnext_small_fuse(
        pretrained=True,  # 加载主干预训练权重
        num_classes=2,
        drop_path_rate=0.2,
        use_fuse=True  # 启用FUSE模块
    )
    model.eval()  # 纯分析模式

    # 第一步：计算参数（MB）和连接数（FLOPs）
    calculate_model_params_flops(model, input_size=(3, 224, 224))

    # 第二步：解析模型层级结构
    analyze_model_layers(model, input_size=(3, 224, 224))