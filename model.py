import torch
import torch.nn as nn


class AOTModel(nn.Module):
    def __init__(self, args, num_class, input_dim):
        super(AOTModel, self).__init__()
        self.n_class = num_class
        self.nbit = args.nbit

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.BatchNorm1d(input_dim),
            nn.ReLU(inplace=False),
        )

        self.hash_projector = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=False),
            nn.Linear(1024, args.nbit),
            nn.Tanh()
        )

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, num_class)
        )

    def forward(self, x):
        feat = self.encoder(x)
        hash_code = self.hash_projector(feat)
        pred = self.classifier(feat)
        return feat, hash_code, pred

    def forward_from_feature(self, feat):
        hash_code = self.hash_projector(feat)
        pred = self.classifier(feat)
        return hash_code, pred

    def get_hash_code(self, x):
        feat = self.encoder(x)
        hash_code = self.hash_projector(feat)
        return hash_code
