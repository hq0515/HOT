import os
import sys
import torch
import torch.nn.functional as F
import torch.optim as optim
import logging
import json
import numpy as np
from datetime import datetime

from config import get_config
from model import AOTModel
from load_data import get_loader_source, get_loader_target
from memory_bank import SourceMemoryBank, extract_source_prototypes
from ot_solver import (SinkhornSolver, prototype_ot_alignment,
                       class_conditional_ot_epoch,
                       compute_batch_prototype_cost_matrix)
from losses import AOTLoss
from utils import seed_setting, TargetPrototypeManager, feature_augmentation
from evaluate import mean_average_precision


def _nearest_neighbor_mixup(feat_s, label_s, feat_t, soft_labels_t, n_classes, alpha=0.2):
    feat_s_norm = F.normalize(feat_s.detach(), dim=1)
    feat_t_norm = F.normalize(feat_t.detach(), dim=1)
    nn_idx = (feat_t_norm @ feat_s_norm.t()).argmax(dim=1)

    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0

    mixed_feat = lam * feat_t + (1 - lam) * feat_s[nn_idx]
    label_s_onehot = F.one_hot(label_s, num_classes=n_classes).float()
    mixed_labels = lam * soft_labels_t + (1 - lam) * label_s_onehot[nn_idx]

    return mixed_feat, mixed_labels


def setup_logger(args):
    log_dir = f'logs/{args.dataset}/{args.domain}'
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_suffix = f'_{args.exp_name}' if args.exp_name else ''
    log_file = f'{log_dir}/HOT_{args.nbit}bit{exp_suffix}_{timestamp}.log'

    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return log_file


def compress(model, dataloader):
    model.eval()
    codes, labels = [], []
    for data, label, _ in dataloader:
        data = data.cuda()
        with torch.no_grad():
            binary_code = torch.sign(model.get_hash_code(data))
        codes.append(binary_code)
        label = label.view(-1)
        label_onehot = torch.zeros(label.size(0), model.n_class)
        label_onehot.scatter_(1, label.unsqueeze(1), 1)
        labels.append(label_onehot)
    model.train()
    return torch.cat(codes), torch.cat(labels)


def test(model, database_loader, query_loader):
    db_codes, db_labels = compress(model, database_loader)
    qu_codes, qu_labels = compress(model, query_loader)
    mAP = mean_average_precision(
        qu_codes.cuda(), db_codes.cuda(),
        qu_labels.cuda(), db_labels.cuda(), 'cuda') * 100
    return mAP


def train_one_epoch(epoch, model, src_loader, tgt_train_loader,
                    memory_bank, prototype_manager, ot_solver, loss_fn,
                    optimizer, args):
    model.train()
    total_losses = {
        'total': 0, 'src': 0, 'POT': 0, 'soft': 0,
        'mix': 0, 'con': 0, 'recon': 0, 'sign': 0
    }
    n_batches = 0

    model.eval()
    with torch.no_grad():
        for data_s, label_s, idx_s in src_loader:
            data_s = data_s.cuda()
            label_s = label_s.squeeze().cuda()
            feat_s_mb, _, _ = model(data_s)
            memory_bank.update(idx_s.cuda(), feat_s_mb, label_s)

        all_target_features_list = []
        for data_t, _, _ in tgt_train_loader:
            feat_t_mb, _, _ = model(data_t.cuda())
            all_target_features_list.append(feat_t_mb)
        all_target_features = torch.cat(all_target_features_list, dim=0)
    model.train()

    memory_bank.build_class_indices()

    source_prototypes = extract_source_prototypes(memory_bank, normalize=True)
    target_prototypes = prototype_manager.update(all_target_features, epoch)

    P_star, _ = prototype_ot_alignment(
        source_prototypes, target_prototypes, args, ot_solver)

    all_source_features = memory_bank.get_all_features()
    all_source_labels = memory_bank.get_all_labels()

    soft_labels_all = class_conditional_ot_epoch(
        all_source_features, all_source_labels,
        all_target_features, P_star, ot_solver,
        target_prototypes=target_prototypes,
        cluster_temperature=args.cluster_temperature,
        top_k=args.top_k_match,
        partial_capacity=args.partial_capacity,
        epoch_ot_max_iter=args.epoch_ot_max_iter,
    )

    soft_labels_safe = torch.clamp(soft_labels_all, min=1e-10)
    uncertainty_all = -torch.sum(soft_labels_all * torch.log(soft_labels_safe), dim=1)
    threshold = torch.quantile(uncertainty_all, args.uncertainty_percentile)

    for batch_idx, ((data_s, label_s, idx_s), (data_t, _, idx_t)) in \
            enumerate(zip(src_loader, tgt_train_loader)):

        data_s = data_s.cuda()
        label_s = label_s.squeeze().cuda()
        data_t = data_t.cuda()
        idx_t = idx_t.cuda()

        feat_s, hash_s, pred_s = model(data_s)
        feat_t, hash_t, pred_t = model(data_t)

        soft_labels = soft_labels_all[idx_t].to(feat_t.device)
        uncertainty = uncertainty_all[idx_t].to(feat_t.device)
        confident_mask = (uncertainty < threshold).float()
        uncertain_mask = (uncertainty >= threshold).float()

        mixed_feat, mixed_labels = _nearest_neighbor_mixup(
            feat_s, label_s, feat_t, soft_labels,
            n_classes=model.n_class, alpha=args.mixup_alpha)
        hash_mix, pred_mix = model.forward_from_feature(mixed_feat)

        feat_t_aug1 = feature_augmentation(feat_t, args.aug_noise_std, args.aug_dropout)
        feat_t_aug2 = feature_augmentation(feat_t, args.aug_noise_std, args.aug_dropout)
        hash_aug1, _ = model.forward_from_feature(feat_t_aug1)
        hash_aug2, _ = model.forward_from_feature(feat_t_aug2)

        cost_local = compute_batch_prototype_cost_matrix(
            feat_s, label_s, feat_t,
            target_prototypes, source_prototypes,
            n_classes=model.n_class,
            temperature=args.cluster_temperature)

        L_src = loss_fn.compute_L_src(pred_s, label_s)
        L_POT = loss_fn.compute_L_POT(P_star, cost_local)
        L_soft = loss_fn.compute_L_soft(pred_t, soft_labels, confident_mask)
        L_mix = loss_fn.compute_L_mix(pred_mix, mixed_labels)
        L_con = loss_fn.compute_L_con(hash_aug1, hash_aug2, uncertain_mask)
        L_recon = loss_fn.compute_L_recon(hash_s, hash_t, feat_s, feat_t, label_s)
        L_sign = loss_fn.compute_L_sign(torch.cat([hash_s, hash_t], dim=0))

        total_loss, loss_dict = loss_fn.compute_total_loss(
            L_src, L_POT, L_soft, L_mix, L_con, L_recon, L_sign)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        for key in total_losses:
            total_losses[key] += loss_dict[key]
        n_batches += 1

    for key in total_losses:
        total_losses[key] /= n_batches

    return total_losses


def train(args):
    log_file = setup_logger(args)
    seed_setting(args.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    source_domain = args.domain.split('To')[0]
    target_domain = args.domain.split('To')[1]

    if args.dataset == 'Office-Home':
        base_path = 'datasets/OfficeHome_mat/'
    elif args.dataset == 'Office-31':
        base_path = 'datasets/Office31_mat/'
    elif args.dataset == 'Digits':
        base_path = 'datasets/Digits/'
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    src_loader, n_class, feat_dim, src_dataset = get_loader_source(
        args.batch_size, base_path, source_domain)
    tgt_loader, tgt_dataset = get_loader_target(
        args.batch_size, base_path, target_domain)
    tgt_train_loader = tgt_loader['train']
    tgt_test_loader = tgt_loader['query']

    model = AOTModel(args, n_class, feat_dim).cuda()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_epoch, eta_min=1e-6
    ) if args.use_lr_scheduler else None

    memory_bank = SourceMemoryBank(len(src_dataset), feat_dim, n_class)
    prototype_manager = TargetPrototypeManager(
        n_clusters=args.n_clusters, feature_dim=feat_dim,
        momentum=args.ema_momentum, warmup_epochs=args.warmup_epochs)
    ot_solver = SinkhornSolver(reg=args.ot_reg, max_iter=args.ot_max_iter)
    loss_fn = AOTLoss(args)

    best_mAP = 0.0
    results = []

    for epoch in range(1, args.num_epoch + 1):
        losses = train_one_epoch(
            epoch, model, src_loader, tgt_train_loader,
            memory_bank, prototype_manager, ot_solver, loss_fn,
            optimizer, args)

        mAP = test(model, src_loader, tgt_test_loader)
        results.append({'epoch': epoch, 'mAP': mAP, 'losses': losses})

        logging.info(f"[Epoch {epoch}] mAP: {mAP:.2f}%  Loss: {losses['total']:.4f}")

        if scheduler is not None:
            scheduler.step()

        if mAP > best_mAP:
            best_mAP = mAP
            if args.save_model:
                model_dir = f'models/{args.dataset}/{args.domain}/{args.nbit}'
                os.makedirs(model_dir, exist_ok=True)
                torch.save(model.state_dict(), f'{model_dir}/best.pth')

    result_dir = f'results/{args.dataset}/{args.domain}'
    os.makedirs(result_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_suffix = f'_{args.exp_name}' if args.exp_name else ''
    result_file = f'{result_dir}/HOT_{args.nbit}bit{exp_suffix}_{timestamp}.json'

    class _TensorEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, torch.Tensor):
                return obj.item() if obj.numel() == 1 else obj.tolist()
            return super().default(obj)

    with open(result_file, 'w') as f:
        json.dump({'best_mAP': best_mAP, 'results': results},
                  f, indent=2, cls=_TensorEncoder)

    logging.info(f"Best mAP: {best_mAP:.2f}%")
    return best_mAP


if __name__ == '__main__':
    args = get_config()
    train(args)
