import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import trunc_normal_, DropPath


# ======================== 1. ConvNeXt 模型定义（保留核心） ========================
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
    r""" ConvNeXt基础块（内部层级：深度卷积→LayerNorm→线性层1→GELU→线性层2→残差连接） """

    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)  # 深度卷积层
        self.norm = LayerNorm(dim, eps=1e-6)  # LayerNorm层
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # 1x1卷积（全连接层实现）
        self.act = nn.GELU()  # 激活层
        self.pwconv2 = nn.Linear(4 * dim, dim)  # 1x1卷积（全连接层实现）
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)),
                                  requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # 维度转换（为适配LayerNorm）
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # 维度还原
        x = input + self.drop_path(x)  # 残差连接
        return x


class ConvNeXt(nn.Module):
    r""" ConvNeXt主模型（整体连接：Stem→Downsample×3→Stage×4→Norm→Head） """

    def __init__(self, in_chans=3, num_classes=2,
                 depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], drop_path_rate=0.,
                 layer_scale_init_value=1e-6, head_init_scale=1.):
        super().__init__()

        # ========== 模块1：Stem层（输入层） ==========
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),  # 卷积层
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first")  # LayerNorm层
        )

        # ========== 模块2：下采样层（3个） ==========
        self.downsample_layers = nn.ModuleList()
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),  # LayerNorm层
                    nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2)  # 卷积层
                )
            )

        # ========== 模块3：特征提取Stage（4个，每个包含多个Block） ==========
        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            self.stages.append(
                nn.Sequential(
                    *[Block(dim=dims[i], drop_path=dp_rates[cur + j],
                            layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]
                )
            )
            cur += depths[i]

        # ========== 模块4：最终归一化层 ==========
        self.norm = LayerNorm(dims[-1], eps=1e-6)  # LayerNorm层

        # ========== 模块5：分类头（全连接层） ==========
        self.head = nn.Linear(dims[-1], num_classes)  # 全连接层

        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        self.head.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # ========== 层连接路径（核心） ==========
        x = self.stem(x)  # 输入 → Stem层
        for i in range(4):
            x = self.stages[i](x)  # Stem → Stage 1 → Stage 2 → Stage 3 → Stage 4
            if i < 3:
                x = self.downsample_layers[i](
                    x)  # Stage 1→Downsample 1→Stage 2→Downsample 2→Stage 3→Downsample 3→Stage 4
        x = self.norm(x.mean([-2, -1]))  # Stage 4 → 全局平均池化 → Norm层
        x = self.head(x)  # Norm层 → 全连接头 → 输出
        return x


# ======================== 2. 核心功能：解析模型层级结构（对标Matlab） ========================
def analyze_model_layers(model, input_size=(3, 224, 224)):
    """
    解析ConvNeXt模型的层级结构，输出：
    1. 各类层的数量统计（卷积/全连接/归一化/激活等）
    2. 层与层的连接关系（按Matlab深度网络设计器格式）
    3. 关键层的输入输出维度
    """
    # 初始化统计字典
    layer_stats = {
        "Conv2d（卷积层）": 0,
        "Linear（全连接层）": 0,
        "LayerNorm（归一化层）": 0,
        "GELU（激活层）": 0,
        "DropPath（随机深度层）": 0,
        "Sequential（组合层）": 0,
        "Identity（恒等层）": 0,
        "总层数（基础层）": 0
    }

    # 存储层级连接关系
    layer_connection = []
    layer_id = 0

    # 递归遍历所有层
    def traverse_layers(module, parent_name="Root", depth=0):
        nonlocal layer_id
        prefix = "  " * depth  # 缩进，模拟层级
        for name, sub_module in module.named_children():
            layer_id += 1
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
            elif layer_type == "DropPath":
                layer_stats["DropPath（随机深度层）"] += 1
            elif layer_type == "Sequential":
                layer_stats["Sequential（组合层）"] += 1
            elif layer_type == "Identity":
                layer_stats["Identity（恒等层）"] += 1

            # 排除组合层，统计基础层数量
            if layer_type not in ["Sequential", "ModuleList"]:
                layer_stats["总层数（基础层）"] += 1

            # 记录层级连接
            layer_info = f"{prefix}[{layer_id}] {parent_name}.{name} → {layer_type}"
            layer_connection.append(layer_info)

            # 递归遍历子层（如果是组合层）
            if hasattr(sub_module, "named_children") and len(list(sub_module.named_children())) > 0:
                traverse_layers(sub_module, parent_name=f"{parent_name}.{name}", depth=depth + 1)

    # 第一步：遍历模型，统计并记录层级
    print("=" * 80)
    print("📋 ConvNeXt模型层级结构（对标Matlab深度网络设计器）")
    print("=" * 80)
    traverse_layers(model)

    # 第二步：打印层级连接关系（核心）
    print("\n🔗 层与层的连接关系（执行路径）：")
    print("=" * 80)
    connection_path = [
        "输入 (3,224,224) → Stem层（Conv2d+LayerNorm） → 输出 (96,56,56)",
        "Stem层 → Stage 1（3个Block，每个Block：DWConv+LayerNorm+Linear+GELU+Linear） → 输出 (96,56,56)",
        "Stage 1 → Downsample 1（LayerNorm+Conv2d） → 输出 (192,28,28)",
        "Downsample 1 → Stage 2（3个Block） → 输出 (192,28,28)",
        "Stage 2 → Downsample 2（LayerNorm+Conv2d） → 输出 (384,14,14)",
        "Downsample 2 → Stage 3（9个Block） → 输出 (384,14,14)",
        "Stage 3 → Downsample 3（LayerNorm+Conv2d） → 输出 (768,7,7)",
        "Downsample 3 → Stage 4（3个Block） → 输出 (768,7,7)",
        "Stage 4 → 全局平均池化 (768,) → LayerNorm → 全连接层 (2,) → 输出（二分类）"
    ]
    for i, path in enumerate(connection_path):
        print(f"{i + 1}. {path}")

    # 第三步：打印层数量统计
    print("\n📊 各类层数量统计：")
    print("=" * 80)
    for key, value in layer_stats.items():
        print(f"{key}: {value}")

    # 第四步：验证关键层输入输出维度
    print("\n📐 关键层输入输出维度验证：")
    print("=" * 80)
    input_tensor = torch.randn(1, *input_size)  # batch_size=1, (3,224,224)
    with torch.no_grad():
        # Stem层输出
        stem_out = model.stem(input_tensor)
        print(f"Stem层输入维度: {input_tensor.shape} → 输出维度: {stem_out.shape}")

        # Stage 1 + Downsample 1输出
        stage1_out = model.stages[0](stem_out)
        down1_out = model.downsample_layers[0](stage1_out)
        print(f"Stage 1输出维度: {stage1_out.shape} → Downsample 1输出维度: {down1_out.shape}")

        # 最终输出
        final_out = model(input_tensor)
        print(f"模型最终输出维度: {final_out.shape}（二分类，输出2个概率值）")


# ======================== 3. 主函数：运行分析 ========================
if __name__ == "__main__":
    # 初始化模型（ConvNeXt-Small，二分类）
    model = ConvNeXt(
        depths=[3, 3, 9, 3],  # Stage 1-4的Block数量
        dims=[96, 192, 384, 768],  # 各Stage通道数
        num_classes=2
    )
    model.eval()  # 评估模式

    # 解析模型层级（核心）
    analyze_model_layers(model, input_size=(3, 224, 224))