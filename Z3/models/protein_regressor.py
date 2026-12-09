import torch
import torch.nn as nn


class CustomLoss(nn.Module):
    def __init__(self, mse_weight=1.0, l1_weight=0.05):
        super().__init__()
        self.mse = nn.MSELoss()
        self.mse_weight = mse_weight
        self.l1_weight = l1_weight

    def forward(self, pred, target):
        mse_loss = self.mse(pred, target)
        l1_loss = torch.mean(torch.abs(pred - target))
        return self.mse_weight * mse_loss + self.l1_weight * l1_loss


class IdentityAttention(nn.Module):
    def forward(self, x, return_weight=False):
        if return_weight: 
            weight = torch.ones_like(x)
            return x, weight
        return x


class FeatureSEAttention(nn.Module):
    def __init__(self, dim: int, reduction: int = 16):
        super().__init__()
        hidden_dim = max(8, dim // reduction)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, x, return_weight=False):
        attn_weight = self.net(x)
        out = x * attn_weight
        if return_weight:
            return out, attn_weight
        return out


class FeatureGateAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, x, return_weight=False):
        attn_weight = self.net(x)
        out = x * attn_weight
        if return_weight:
            return out, attn_weight
        return out


class BottleneckAttention(nn.Module):
    def __init__(self, dim: int, bottleneck_ratio: int = 8):
        super().__init__()
        hidden_dim = max(16, dim // bottleneck_ratio)
        self.down = nn.Linear(dim, hidden_dim)
        self.up = nn.Linear(hidden_dim, dim)
        self.act = nn.GELU()
        self.gate = nn.Sigmoid()

    def forward(self, x, return_weight=False):
        weights = self.up(self.act(self.down(x)))
        attn_weight = self.gate(weights)
        out = x * attn_weight
        if return_weight:
            return out, attn_weight
        return out


class DifferentialAttention(nn.Module):
    def __init__(self, dim: int, reduction: int = 16):
        super().__init__()
        hidden_dim = max(8, dim // reduction)
        self.value_proj = nn.Linear(dim, dim)
        self.gate_proj = nn.Sequential(
            nn.Linear(dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, x, return_weight=False):
        mean_token = x.mean(dim=1, keepdim=True)
        deviation = x - mean_token
        gate_input = torch.cat([x, deviation], dim=1)
        gate = self.gate_proj(gate_input)
        value = self.value_proj(x)
        out = x + gate * value
        if return_weight:
            return out, gate
        return out


class HybridAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.local_gate = FeatureGateAttention(dim)
        self.global_se = FeatureSEAttention(dim, reduction=16)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, return_weight=False):
        x_gate, w_gate = self.local_gate(x, return_weight=True)
        x_se, w_se = self.global_se(x, return_weight=True)
        mixed = 0.5 * (x_gate + x_se)
        out = self.norm(x + mixed)
        avg_weight = (w_gate + w_se) / 2.0
        if return_weight:
            return out, avg_weight
        return out


class StageAwareAttention(nn.Module):
    def __init__(self, dim: int, attention_type: str = "none"):
        super().__init__()
        self.attention_type = attention_type.lower()
        self.block = self._build_block(dim, self.attention_type)

    def _build_block(self, dim: int, attention_type: str):
        if attention_type == "none":
            return IdentityAttention()
        if attention_type == "se":
            return FeatureSEAttention(dim)
        if attention_type == "gate":
            return FeatureGateAttention(dim)
        if attention_type == "bottleneck":
            return BottleneckAttention(dim)
        if attention_type == "differential":
            return DifferentialAttention(dim)
        if attention_type == "hybrid":
            return HybridAttention(dim)
        raise ValueError(f"Unsupported attention_type: {attention_type}")

    def forward(self, x, return_weight=False):
        if return_weight:
            return self.block(x, return_weight=True)
        return self.block(x)


class ProteinRegressor(nn.Module):
    def __init__(
        self,
        input_dim=1024,
        dropout_rate=0.15,
        use_batch_norm=True,
        use_residual=True,
        input_attention_type="none",
        hidden_attention_type="none",
        residual_attention_type="none",
    ):
        super().__init__()
        self.use_batch_norm = use_batch_norm
        self.use_residual = use_residual
        self.input_attention_type = input_attention_type
        self.hidden_attention_type = hidden_attention_type
        self.residual_attention_type = residual_attention_type

        self.input_attention = StageAwareAttention(input_dim, input_attention_type)

        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512) if use_batch_norm else nn.Identity(),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )

        self.hidden_attention = StageAwareAttention(512, hidden_attention_type)

        self.layer2 = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256) if use_batch_norm else nn.Identity(),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )

        if use_residual:
            self.res_proj = nn.Linear(512, 256)
            self.residual_attention = StageAwareAttention(256, residual_attention_type)
        else:
            self.residual_attention = IdentityAttention()

        self.output_layer = nn.Linear(256, 1)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def get_attention_config(self):
        return {
            "input_attention_type": self.input_attention_type,
            "hidden_attention_type": self.hidden_attention_type,
            "residual_attention_type": self.residual_attention_type,
        }

    def forward(self, x, return_attn=False):
        attn_input, attn_hidden, attn_residual = None, None, None

        if return_attn:
            x, attn_input = self.input_attention(x, return_weight=True)
            x1 = self.layer1(x)
            x1, attn_hidden = self.hidden_attention(x1, return_weight=True)

            if self.use_residual:
                x2 = self.layer2(x1)
                res_feat = self.res_proj(x1)
                res_feat, attn_residual = self.residual_attention(res_feat, return_weight=True)
                x2 = x2 + res_feat
            else:
                x2 = self.layer2(x1)
                attn_residual = torch.zeros((x.shape[0], 256), device=x.device)
            pred = self.output_layer(x2)
            return pred, attn_input, attn_hidden, attn_residual
        else:
            x = self.input_attention(x)
            x1 = self.layer1(x)
            x1 = self.hidden_attention(x1)
            if self.use_residual:
                x2 = self.layer2(x1) + self.residual_attention(self.res_proj(x1))
            else:
                x2 = self.layer2(x1)
            pred = self.output_layer(x2)
            return pred