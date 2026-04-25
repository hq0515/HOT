import torch
import torch.nn.functional as F


class SourceMemoryBank:
    def __init__(self, n_samples, feature_dim, n_classes):
        self.n_samples = n_samples
        self.feature_dim = feature_dim
        self.n_classes = n_classes
        self.features = None
        self.labels = None
        self.class_indices = [[] for _ in range(n_classes)]
        self.is_initialized = False

    def initialize(self, device):
        self.features = torch.zeros(self.n_samples, self.feature_dim, device=device)
        self.labels = torch.zeros(self.n_samples, dtype=torch.long, device=device)
        self.is_initialized = True

    def update(self, indices, features, labels):
        if not self.is_initialized:
            self.initialize(features.device)
        self.features[indices] = features.detach()
        self.labels[indices] = labels.detach()

    def build_class_indices(self):
        self.class_indices = [[] for _ in range(self.n_classes)]
        for idx in range(self.n_samples):
            label = self.labels[idx].item()
            self.class_indices[label].append(idx)

    def get_class_features(self, class_id):
        indices = self.class_indices[class_id]
        if len(indices) == 0:
            return None
        return self.features[indices]

    def get_all_features(self):
        return self.features

    def get_all_labels(self):
        return self.labels


def extract_source_prototypes(memory_bank, normalize=True):
    n_classes = memory_bank.n_classes
    feature_dim = memory_bank.feature_dim
    device = memory_bank.features.device

    prototypes = torch.zeros(n_classes, feature_dim, device=device)
    for c in range(n_classes):
        class_features = memory_bank.get_class_features(c)
        if class_features is not None:
            prototypes[c] = class_features.mean(dim=0)

    if normalize:
        prototypes = F.normalize(prototypes, dim=1)

    return prototypes
