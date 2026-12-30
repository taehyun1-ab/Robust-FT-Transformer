import torch
import torch.nn as nn


class MLPClassifier(nn.Module):
    def __init__(self, width, hp):
        super().__init__()
        blocks = []
        for _ in range(hp["num_layers"]):
            h = hp["hidden_dim"]
            blocks += [
                nn.Linear(width, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(hp["dropout"]),
            ]
            width = h
        self.network = nn.Sequential(*blocks, nn.Linear(width, 2))

    def forward(self, x, mask):
        return self.network(x)


class FTTransformer(nn.Module):
    def __init__(self, pre, hp, learned):
        super().__init__()
        d = hp["d_model"]
        self.nc = len(pre.num)
        self.cont_weight = nn.Parameter(torch.randn(self.nc, d) * 0.02)
        self.cont_bias = nn.Parameter(torch.zeros(self.nc, d))
        self.cat_embeddings = nn.ModuleList([nn.Embedding(c, d) for c in pre.cards])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        if learned:
            self.feature_mask_token = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=hp["n_heads"],
            dim_feedforward=4 * d,
            dropout=hp["dropout"],
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=hp["n_layers"])
        self.classifier = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Dropout(hp["dropout"]),
            nn.Linear(d, 2),
        )

    def forward(self, x, mask):
        num = x[:, : self.nc, None] * self.cont_weight + self.cont_bias
        cats = [
            emb(x[:, self.nc + i].long())[:, None, :]
            for i, emb in enumerate(self.cat_embeddings)
        ]
        z = torch.cat([num] + cats, dim=1)
        if hasattr(self, "feature_mask_token"):
            z = torch.where(mask.unsqueeze(-1), self.feature_mask_token, z)
        seq = torch.cat([self.cls_token.expand(len(x), -1, -1), z], dim=1)
        return self.classifier(self.transformer(seq)[:, 0, :])
