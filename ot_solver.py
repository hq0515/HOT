import torch
import torch.nn.functional as F


class SinkhornSolver:
    def __init__(self, reg=0.01, max_iter=100, threshold=1e-9):
        self.reg = reg
        self.max_iter = max_iter
        self.threshold = threshold

    def sinkhorn_partial(self, cost_matrix, a, b):
        K = torch.exp(-cost_matrix / self.reg)
        u = torch.ones(cost_matrix.shape[0], device=cost_matrix.device)
        v = torch.ones(cost_matrix.shape[1], device=cost_matrix.device)

        for _ in range(self.max_iter):
            u_old = u.clone()
            u = a / (K @ v + 1e-10)
            Ktu = K.t() @ u
            v = torch.min(b / (Ktu + 1e-10), torch.ones_like(v))
            if torch.abs(u - u_old).max() < self.threshold:
                break

        return torch.diag(u) @ K @ torch.diag(v)


def compute_cosine_distance_matrix(X, Y):
    X_norm = F.normalize(X, dim=1)
    Y_norm = F.normalize(Y, dim=1)
    return 1 - X_norm @ Y_norm.t()


def compute_soft_cluster_assignment(feat_t, target_prototypes, temperature=0.1):
    feat_t_norm = F.normalize(feat_t, dim=1)
    proto_norm = F.normalize(target_prototypes.detach(), dim=1)
    sim = feat_t_norm @ proto_norm.t()
    return F.softmax(sim / temperature, dim=1)


def compute_batch_prototype_cost_matrix(feat_s, label_s, feat_t,
                                        target_prototypes,
                                        source_prototypes_fallback,
                                        n_classes, temperature=0.1):
    src_protos_local = []
    for c in range(n_classes):
        mask = (label_s == c)
        if mask.sum() > 0:
            src_protos_local.append(feat_s[mask].mean(dim=0))
        else:
            src_protos_local.append(source_prototypes_fallback[c].detach())
    src_protos_local = F.normalize(torch.stack(src_protos_local), dim=1)

    soft_assign = compute_soft_cluster_assignment(feat_t, target_prototypes, temperature)
    tgt_protos_local = F.normalize(soft_assign.t() @ feat_t, dim=1)

    return compute_cosine_distance_matrix(src_protos_local, tgt_protos_local)


def prototype_ot_alignment(source_prototypes, target_prototypes, args, solver):
    C = source_prototypes.shape[0]
    K = target_prototypes.shape[0]
    device = source_prototypes.device

    cost_matrix = compute_cosine_distance_matrix(source_prototypes, target_prototypes)
    a = torch.ones(C, device=device) / C
    b = torch.ones(K, device=device) / K * args.partial_capacity

    P_star = solver.sinkhorn_partial(cost_matrix, a, b)
    ot_cost = torch.sum(P_star * cost_matrix)

    return P_star.detach(), ot_cost


def _sinkhorn_partial_fast(cost_matrix, a, b, reg, max_iter, threshold=1e-9):
    K = torch.exp(-cost_matrix / reg)
    u = torch.ones(cost_matrix.shape[0], device=cost_matrix.device)
    v = torch.ones(cost_matrix.shape[1], device=cost_matrix.device)
    for _ in range(max_iter):
        u_old = u
        u = a / (K @ v + 1e-10)
        Ktu = K.t() @ u
        v = torch.min(b / (Ktu + 1e-10), torch.ones_like(v))
        if torch.abs(u - u_old).max() < threshold:
            break
    return u.unsqueeze(1) * K * v.unsqueeze(0)


def class_conditional_ot_epoch(feat_s_all, label_s_all, feat_t_all,
                                P_star, solver,
                                target_prototypes=None,
                                cluster_temperature=0.1,
                                top_k=2,
                                partial_capacity=1.1,
                                epoch_ot_max_iter=30):
    N_t = feat_t_all.shape[0]
    C = P_star.shape[0]
    device = feat_s_all.device

    feat_s_all = feat_s_all.detach()
    feat_t_all = feat_t_all.detach()
    P_star = P_star.detach()

    full_cost = compute_cosine_distance_matrix(feat_s_all, feat_t_all)

    if target_prototypes is not None:
        soft_assign = compute_soft_cluster_assignment(
            feat_t_all, target_prototypes, cluster_temperature
        ).detach()
    else:
        soft_assign = None

    soft_labels_acc = torch.zeros(N_t, C, device=device)

    for c in range(C):
        idx_s_c = (label_s_all == c).nonzero(as_tuple=True)[0]
        if len(idx_s_c) == 0:
            continue

        n_s_c = len(idx_s_c)
        a_c = torch.ones(n_s_c, device=device) / n_s_c
        cost_s_c = full_cost[idx_s_c]

        _, top_k_clusters = torch.topk(P_star[c], min(top_k, P_star.shape[1]))

        for k in top_k_clusters:
            p_ck = P_star[c, k].item()
            if p_ck < 1e-8:
                continue

            if soft_assign is not None:
                b_k = soft_assign[:, k]
                b_sum = b_k.sum()
                b_t = (b_k / (b_sum + 1e-10)) * partial_capacity if b_sum > 1e-8 \
                      else torch.ones(N_t, device=device) / N_t * partial_capacity
            else:
                b_t = torch.ones(N_t, device=device) / N_t * partial_capacity

            Q_ck = _sinkhorn_partial_fast(
                cost_s_c, a_c, b_t,
                reg=solver.reg,
                max_iter=epoch_ot_max_iter,
                threshold=solver.threshold
            )

            soft_labels_acc[:, c] += Q_ck.sum(dim=0) * p_ck

    return soft_labels_acc / (soft_labels_acc.sum(dim=1, keepdim=True) + 1e-10)
