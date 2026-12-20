import torch
import torch.nn as nn

class MutiScaleFeatureExtraction(nn.Module):
    def __init__(self, feature_dim, num_heads, dropout=0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        
        # 多尺度特征提取
        self.scale_extractors = nn.ModuleList()
        for _ in range(num_heads):
            extractor = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, feature_dim),
                nn.Dropout(dropout)
            )
            self.scale_extractors.append(extractor)
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.Tanh(),
            nn.Linear(feature_dim, 1)
        )
        
        # 特征融合
        self.fusion = nn.Linear(feature_dim * num_heads, feature_dim)
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, feature_dim]
        batch_size, seq_len, feature_dim = x.shape
        
        # 多尺度特征提取
        scale_features = []
        for extractor in self.scale_extractors:
            scale_feature = extractor(x)
            scale_features.append(scale_feature)
        
        # 计算注意力权重
        attention_weights = []
        for i, feature in enumerate(scale_features):
            attn = self.attention(feature)
            attn = torch.softmax(attn, dim=1)
            attention_weights.append(attn)
        
        # 应用注意力权重
        weighted_features = []
        for feature, attn in zip(scale_features, attention_weights):
            weighted = feature * attn
            weighted_features.append(weighted)
        
        # 融合特征
        fused = torch.cat(weighted_features, dim=-1)
        fused = self.fusion(fused)
        
        # 计算尺度权重
        scale_weights = torch.cat(attention_weights, dim=-1).mean(dim=1)
        
        # 调整注意力权重的形状以匹配期望的输出
        # 期望的形状: [batch_size, num_heads, seq_len, seq_len]
        # 这里我们创建一个简单的注意力权重矩阵
        attn_weights = torch.zeros((batch_size, self.num_heads, seq_len, seq_len), device=x.device)
        for i in range(self.num_heads):
            attn = attention_weights[i].squeeze(-1)
            attn_weights[:, i, :, :] = attn.unsqueeze(1).repeat(1, seq_len, 1)
        
        return fused, attn_weights, scale_weights
