import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import compute_similarity_matrix


class AOTLoss:
    def __init__(self, args):
        self.args = args
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
        self.lambda_1 = args.lambda_1
        self.lambda_2 = args.lambda_2

    def compute_L_src(self, pred_s, label_s):
        return self.ce_loss(pred_s, label_s)

    def compute_L_POT(self, P_star, cost_matrix):
        return torch.sum(P_star * cost_matrix)

    def compute_L_soft(self, pred_t, soft_labels, confident_mask):
        pred_log = F.log_softmax(pred_t, dim=1)
        kl_div = F.kl_div(pred_log, soft_labels, reduction='none').sum(dim=1)
        n_conf = confident_mask.sum() + 1e-10
        return (kl_div * confident_mask).sum() / n_conf

    def compute_L_mix(self, pred_mix, mixed_labels):
        pred_log_softmax = F.log_softmax(pred_mix, dim=1)
        return F.kl_div(pred_log_softmax, mixed_labels, reduction='batchmean')

    def compute_L_con(self, hash_aug1, hash_aug2, uncertain_mask):
        mse = F.mse_loss(hash_aug1, hash_aug2, reduction='none').sum(dim=1)
        masked_loss = mse * uncertain_mask
        n_uncertain = uncertain_mask.sum() + 1e-10
        return masked_loss.sum() / n_uncertain

    def compute_L_recon(self, hash_s, hash_t, feat_s, feat_t, label_s):
        label_s_expanded = label_s.unsqueeze(1)
        S_I = (label_s_expanded == label_s_expanded.t()).float()
        S_h_s = compute_similarity_matrix(hash_s, normalize=True)
        L_recon_src = self.mse_loss(S_h_s, 1.1 * S_I)

        S_f_st = compute_similarity_matrix(feat_s, feat_t, normalize=True)
        S_h_st = compute_similarity_matrix(hash_s, hash_t, normalize=True)
        L_recon_st = self.mse_loss(S_f_st, S_h_st)

        return L_recon_src + L_recon_st

    def compute_L_sign(self, hash_code):
        binary_code = torch.sign(hash_code)
        return self.mse_loss(hash_code, binary_code)

    def compute_total_loss(self, L_src, L_POT, L_soft, L_mix, L_con,
                           L_recon, L_sign):
        L_align = L_POT + L_soft + L_mix
        L_aux = L_recon + L_sign
        total_loss = L_src + self.lambda_1 * L_align + self.lambda_2 * L_con + L_aux

        loss_dict = {
            'total': total_loss.item(),
            'src': L_src.item(),
            'POT': L_POT.item(),
            'soft': L_soft.item(),
            'mix': L_mix.item(),
            'con': L_con.item(),
            'recon': L_recon.item(),
            'sign': L_sign.item()
        }

        return total_loss, loss_dict
