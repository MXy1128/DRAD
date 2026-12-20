import torch
import torch.nn as nn
import sys
from pathlib import Path
from .MSFE import AdaptiveAttentionModule

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class RA_BiGRU_VAE(nn.Module):
    def __init__(
            self,
            input_dim,
            seq_len,
            gru_hidden=128,
            latent_dim=64,
            num_heads=4,
            dropout=0.1,
            cycle_len=24,
            num_gru_layers=1,
            use_residual=True,
            use_attention=False,
            use_ama=True,
            use_tc=True,
            decomposition_method=None,
            decomposition_kwargs=None
    ):
        super().__init__()
        self.seq_len = seq_len
        self.cycle_len = cycle_len
        self.num_gru_layers = num_gru_layers
        self.use_residual = use_residual
        self.use_attention = use_attention
        self.use_ama = use_ama
        self.use_tc = use_tc
        self.decomposition_method = decomposition_method
        self.decomposition_kwargs = decomposition_kwargs or {}

        # 1. AMA模块
        if self.use_ama:
            msfe_hidden_dim = ((256 + num_heads - 1) // num_heads) * num_heads
            self.ama = AdaptiveAttentionModule(
                feature_dim=input_dim,
                hidden_dim=msfe_hidden_dim,
                num_heads=num_heads,
                dropout=dropout
            )

        # 2. 分解方法模块
        if self.decomposition_method:
            # 动态导入分解方法
            from decomposition_methods import get_decomposition_method
            from efficient_decomposition_methods import get_decomposition_method as get_efficient_decomposition_method
            
            # 根据分解方法类型确定需要的参数
            method_kwargs = self.decomposition_kwargs.copy()
            
            # 对于需要input_dim的分解方法
            if self.decomposition_method in ["linear_decomposition", "nonlinear_decomposition", "adaptive_decomposition"]:
                method_kwargs['input_dim'] = input_dim
            
            try:
                # 首先尝试从efficient_decomposition_methods获取
                self.decomposition = get_efficient_decomposition_method(
                    self.decomposition_method,
                    **method_kwargs
                )
            except Exception as e:
                # 如果失败，尝试从decomposition_methods获取
                self.decomposition = get_decomposition_method(
                    self.decomposition_method,
                    **method_kwargs
                )
        elif self.use_residual:
            # 残差投影分解模块（默认）
            self.residual_proj = nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Linear(input_dim, input_dim)
            )

        # 3. BiGRU编码器
        self.gru_encoder = nn.GRU(
            input_dim,
            gru_hidden,
            num_layers=num_gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_gru_layers > 1 else 0
        )

        # 4. 时序注意力模块
        if self.use_attention:
            self.attn = nn.Sequential(
                nn.Linear(gru_hidden * 2, gru_hidden),
                nn.Tanh(),
                nn.Linear(gru_hidden, 1)
            )

        # 5. VAE潜在空间
        self.fc_mu = nn.Linear(gru_hidden * 2, latent_dim)
        self.fc_logvar = nn.Linear(gru_hidden * 2, latent_dim)

        # 6. GRU解码器
        self.gru_decoder = nn.GRU(
            latent_dim,
            gru_hidden,
            num_layers=num_gru_layers,
            batch_first=True,
            dropout=dropout if num_gru_layers > 1 else 0
        )
        self.out_proj = nn.Linear(gru_hidden, input_dim)

        # 7. Dropout层
        self.dropout = nn.Dropout(dropout)

    def encode(self, x):
        gru_out, _ = self.gru_encoder(x)
        gru_out = self.dropout(gru_out)

        if self.use_attention:
            attn_weights = torch.softmax(self.attn(gru_out), dim=1)
            context = (attn_weights * gru_out).sum(dim=1)
        else:
            context = gru_out.mean(dim=1)

        mu = self.fc_mu(context)
        logvar = self.fc_logvar(context)
        return mu, logvar

    def decode(self, z):
        z_seq = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        decoder_out, _ = self.gru_decoder(z_seq)
        decoder_out = self.dropout(decoder_out)
        recon_dev = self.out_proj(decoder_out)
        return recon_dev

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def project_trend(self, inputs):
        trend = self.residual_proj(inputs)
        if hasattr(self, "trend_precision"):
            distance = ((trend @ self.trend_precision) * trend).sum(dim=-1, keepdim=True)
            trend = trend * (self.trend_radius / distance.clamp_min(1e-12).sqrt()).clamp(max=1)
        return trend

    def forward(self, x):
        intermediate_results = {}

        # AMA特征增强
        if self.use_ama:
            x_ama, attn_weights, scale_weights = self.ama(x)
            intermediate_results["x_ama"] = x_ama
            intermediate_results["attn_weights"] = attn_weights
            intermediate_results["scale_weights"] = scale_weights
        else:
            x_ama = x
            # 添加默认值，确保键存在
            intermediate_results["attn_weights"] = torch.zeros((x.shape[0], 1, x.shape[1], x.shape[1])).to(x.device)
            intermediate_results["scale_weights"] = torch.zeros((x.shape[0], 1)).to(x.device)

        # 分解
        if self.decomposition_method:
            # 使用指定的分解方法
            normal_comp, deviation_comp, extra_info = self.decomposition(x_ama)
            intermediate_results["normal_comp"] = normal_comp
            intermediate_results["deviation_comp"] = deviation_comp
            intermediate_results["decomposition_info"] = extra_info
        elif self.use_residual:
            # 残差分解
            normal_comp = self.project_trend(x_ama)
            deviation_comp = x_ama - normal_comp
            intermediate_results["normal_comp"] = normal_comp
            intermediate_results["deviation_comp"] = deviation_comp
        else:
            # 无分解
            deviation_comp = x_ama
            normal_comp = torch.zeros_like(x_ama)
            # 添加默认值，确保键存在
            intermediate_results["normal_comp"] = normal_comp
            intermediate_results["deviation_comp"] = deviation_comp

        # 编码解码
        mu, logvar = self.encode(deviation_comp)
        z = self.reparameterize(mu, logvar)
        recon_dev = self.decode(z)

        # 重构完整序列
        if self.use_residual:
            recon = normal_comp + recon_dev
        else:
            recon = recon_dev

        intermediate_results["mu"] = mu
        intermediate_results["logvar"] = logvar
        intermediate_results["recon_dev"] = recon_dev

        self.intermediate_results = intermediate_results
        return recon, mu, logvar
