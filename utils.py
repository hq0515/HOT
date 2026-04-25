import torch
import torch.nn.functional as F
import numpy as np
import random
import os
import faiss


def seed_setting(seed=2026):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class TargetPrototypeManager:
    def __init__(self, n_clusters, feature_dim, momentum=0.9, warmup_epochs=5):
        self.n_clusters = n_clusters
        self.feature_dim = feature_dim
        self.momentum = momentum
        self.warmup_epochs = warmup_epochs
        self.prototypes = None
        self.is_initialized = False
        self.epoch = 0

    def update(self, target_features, epoch):
        self.epoch = epoch
        new_prototypes = kmeans_clustering(target_features, self.n_clusters)

        if epoch < self.warmup_epochs or not self.is_initialized:
            self.prototypes = new_prototypes
            self.is_initialized = True
        else:
            self.prototypes = self.momentum * self.prototypes + \
                            (1 - self.momentum) * new_prototypes

        self.prototypes = F.normalize(self.prototypes, dim=1)
        return self.prototypes

    def get_prototypes(self):
        return self.prototypes


def kmeans_clustering(features, n_clusters, niter=100, nredo=5):
    features_np = features.detach().cpu().numpy().astype('float32')
    d = features.shape[1]

    kmeans = faiss.Kmeans(
        d=d, k=n_clusters, seed=2026,
        gpu=torch.cuda.is_available(),
        niter=niter, nredo=nredo, verbose=False,
        min_points_per_centroid=1, spherical=True
    )
    kmeans.train(features_np)

    centroids = torch.from_numpy(kmeans.centroids).to(features.device)
    return centroids


def feature_augmentation(feat, noise_std=0.1, dropout_p=0.1):
    noise = torch.randn_like(feat) * noise_std
    mask = (torch.rand(feat.shape, device=feat.device) > dropout_p).float()
    return (feat + noise) * mask


def compute_similarity_matrix(X, Y=None, normalize=True):
    if normalize:
        X = F.normalize(X, dim=1)
        if Y is not None:
            Y = F.normalize(Y, dim=1)

    if Y is None:
        S = X @ X.t()
    else:
        S = X @ Y.t()

    return F.relu(S)
