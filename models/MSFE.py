import torch
import torch.nn as nn


class MultiScaleTemporalFeature(nn.Module):
    """多尺度时序特征提取模块"""

    def __init__(self, feature_dim, hidden_dim=256, dropout=0.1):
        super().__init__()

        # 多尺度时序卷积（捕捉不同时间尺度模式）
        self.conv1 = nn.Conv1d(feature_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(feature_dim, hidden_dim, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(feature_dim, hidden_dim, kernel_size=7, padding=3)

        # 自适应尺度融合
        self.scale_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
            nn.Softmax(dim=-1)
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch, seq_len, feature_dim]
        batch_size, seq_len, feat_dim = x.shape

        # 转置为卷积需要的格式 [batch, feature_dim, seq_len]
        x_t = x.transpose(1, 2)

        # 多尺度特征提取
        feat1 = self.conv1(x_t)  # [batch, hidden, seq_len]
        feat2 = self.conv2(x_t)
        feat3 = self.conv3(x_t)

        # 自适应融合
        combined = torch.cat([feat1, feat2, feat3], dim=1)  # [batch, hidden*3, seq_len]
        combined_avg = combined.mean(dim=2)  # [batch, hidden*3]

        scale_weights = self.scale_fusion(combined_avg)  # [batch, 3]
        scale_weights = scale_weights.unsqueeze(1).unsqueeze(1)  # [batch, 1, 1, 3]

        # 加权融合
        feats = torch.stack([feat1, feat2, feat3], dim=-1)  # [batch, hidden, seq_len, 3]
        fused = torch.sum(feats * scale_weights, dim=-1)  # [batch, hidden, seq_len]

        # 转置回时序格式并归一化
        fused = fused.transpose(1, 2)  # [batch, seq_len, hidden]
        fused = self.norm1(fused)

        return fused, scale_weights.squeeze()


class TemporalAttention(nn.Module):
    """时序注意力机制"""

    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        # 多头注意力
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        # 计算Q, K, V
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, batch, num_heads, seq_len, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # 注意力计算
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 加权输出
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        output = self.out_proj(attn_output)

        return output + x, attn_weights  # 残差连接


class AdaptiveAttentionModule(nn.Module):
    """完整自适应注意力模块"""

    def __init__(self, feature_dim, hidden_dim=256, num_heads=4, dropout=0.1):
        super().__init__()

        # 1. 特征提取层
        self.feature_extractor = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 2. 多尺度时序特征
        self.multi_scale = MultiScaleTemporalFeature(hidden_dim, hidden_dim, dropout)

        # 3. 时序注意力
        self.temporal_attention = TemporalAttention(hidden_dim, num_heads, dropout)

        # 4. 输出投影
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, feature_dim),
            nn.LayerNorm(feature_dim)
        )

    def forward(self, x):
        # 特征提取
        features = self.feature_extractor(x)

        # 多尺度时序特征
        multi_scale_feat, scale_weights = self.multi_scale(features)

        # 时序注意力
        attended_feat, attn_weights = self.temporal_attention(multi_scale_feat)

        # 输出投影（残差连接）
        output = self.output_proj(attended_feat) + x

        return output, attn_weights, scale_weights
