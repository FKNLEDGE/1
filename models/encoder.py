"""
Hybrid Multi-Scale Encoder for CD-SED
Paper Section 3.3.1: Hybrid Multi-Scale Encoder

Architecture: CNN → LSTM → Transformer
- CNN: Extracts local morphological features from high-frequency stream
- LSTM: Models mid-range temporal dependencies
- Transformer: Global context fusion and long-range dependencies
"""

import torch
import torch.nn as nn
import math


class CNNBlock(nn.Module):
    """1D Convolutional block for local feature extraction."""
    def __init__(self, in_channels, out_channels, kernel_size, dropout=0.1):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2  # 'same' padding
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class CNNEncoder(nn.Module):
    
    def __init__(self, input_dim, kernel_sizes, channels, dropout=0.1):
        super(CNNEncoder, self).__init__()
        
        assert len(kernel_sizes) == len(channels), "Kernel sizes and channels must match"
        
        layers = []
        in_ch = input_dim
        for kernel, out_ch in zip(kernel_sizes, channels):
            layers.append(CNNBlock(in_ch, out_ch, kernel, dropout))
            in_ch = out_ch
            
        self.cnn_layers = nn.Sequential(*layers)
        self.output_dim = channels[-1]
        
    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.cnn_layers(x)
        x = x.transpose(1, 2)
        return x


class LSTMEncoder(nn.Module):
    """LSTM encoder for mid-range temporal dependencies."""
    def __init__(self, input_dim, hidden_dim, num_layers=1, bidirectional=False, dropout=0.0):
        super(LSTMEncoder, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.output_dim = hidden_dim * (2 if bidirectional else 1)
        
    def forward(self, x):
        output, (hidden, cell) = self.lstm(x)
        return output


class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class CrossAttentionFusion(nn.Module):
    """Cross-Attention Fusion for heterogeneous sensor streams."""
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super(CrossAttentionFusion, self).__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        # Cross-attention layer: high-freq queries, low-freq keys/values
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Feedforward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x_high_freq, x_low_freq):
        """Fuse high-freq and low-freq features via cross-attention."""
        attn_output, attn_weights = self.cross_attn(
            query=x_high_freq,
            key=x_low_freq,
            value=x_low_freq
        )

        x = self.norm1(x_high_freq + attn_output)
        ffn_output = self.ffn(x)
        fused = self.norm2(x + ffn_output)

        return fused


class TransformerEncoder(nn.Module):
    """Transformer encoder for global context fusion."""
    def __init__(self, d_model, num_layers, num_heads, dim_feedforward, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        self.output_dim = d_model
        
    def forward(self, x):
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        return x


class HybridMultiScaleEncoder(nn.Module):
    """
    Hybrid CNN-LSTM-Transformer Encoder.
    Paper Section 3.3.1
    """
    def __init__(self, config):
        super(HybridMultiScaleEncoder, self).__init__()
        
        # Dimensions
        self.high_freq_dim = len(config['data']['high_freq_features'])
        self.low_freq_dim = len(config['data']['low_freq_features'])
        self.embedding_dim = config['model']['embedding_dim']
        
        # CNN for high-frequency stream (EC, soil_T, soil_m)
        self.cnn = CNNEncoder(
            input_dim=self.high_freq_dim,
            kernel_sizes=config['model']['cnn']['kernel_sizes'],
            channels=config['model']['cnn']['channels'],
            dropout=config['model']['cnn']['dropout']
        )
        
        # LSTM for mid-range temporal modeling
        self.lstm = LSTMEncoder(
            input_dim=self.cnn.output_dim,
            hidden_dim=config['model']['lstm']['hidden_dim'],
            num_layers=config['model']['lstm']['num_layers'],
            bidirectional=config['model']['lstm']['bidirectional'],
            dropout=config['model']['lstm']['dropout']
        )
        
        self.low_freq_proj = nn.Linear(self.low_freq_dim, self.lstm.output_dim)

        self.cross_attn_fusion = CrossAttentionFusion(
            d_model=self.lstm.output_dim,
            num_heads=config['model']['transformer']['num_heads'],
            dropout=config['model']['transformer']['dropout']
        )

        self.transformer = TransformerEncoder(
            d_model=self.lstm.output_dim,
            num_layers=config['model']['transformer']['num_layers'],
            num_heads=config['model']['transformer']['num_heads'],
            dim_feedforward=config['model']['transformer']['dim_feedforward'],
            dropout=config['model']['transformer']['dropout']
        )

        self.final_proj = nn.Linear(self.transformer.output_dim, self.embedding_dim)
        self.pooling = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, high_freq, low_freq):
        """Encode high-freq and low-freq inputs to fixed-size embedding."""
        batch_size = high_freq.size(0)

        cnn_out = self.cnn(high_freq)
        lstm_out = self.lstm(cnn_out)

        low_freq_proj = self.low_freq_proj(low_freq)
        low_freq_expanded = low_freq_proj.unsqueeze(1)

        fused = self.cross_attn_fusion(lstm_out, low_freq_expanded)
        transformer_out = self.transformer(fused)
        projected = self.final_proj(transformer_out)

        pooled = self.pooling(projected.transpose(1, 2))
        embedding = pooled.squeeze(-1)

        return embedding


if __name__ == "__main__":
    """
    Test the encoder with dummy data
    """
    import yaml

    # Load config
    with open('../configs/proto_dann.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Create encoder
    encoder = HybridMultiScaleEncoder(config)

    # Dummy input
    batch_size = 32
    seq_len = 12  # 4h window with 20min intervals = 12 timesteps
    high_freq_dim = 3  # EC, soil_T, soil_m
    low_freq_dim = 5  # t_min, t_mean, t_max, precipitation, sunshine

    high_freq = torch.randn(batch_size, seq_len, high_freq_dim)
    low_freq = torch.randn(batch_size, low_freq_dim)

    # Forward pass
    embedding = encoder(high_freq, low_freq)

    print(f"✅ Input high-freq shape: {high_freq.shape}")
    print(f"✅ Input low-freq shape: {low_freq.shape}")
    print(f"✅ Output embedding shape: {embedding.shape}")
    print(f"✅ Expected: ({batch_size}, 128)")

    assert embedding.shape == (batch_size, 128), "Output shape mismatch!"

    # Verify Cross-Attention module exists
    assert hasattr(encoder, 'cross_attn_fusion'), "❌ Cross-attention fusion module missing!"
    print("✅ Cross-attention fusion module exists")

    # Verify parameter count
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f"✅ Total parameters: {total_params:,}")

    print("\n✅ All tests passed! Cross-attention fusion successfully implemented.")
