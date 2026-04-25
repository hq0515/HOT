import argparse


def get_config():
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', type=str, default='Office-Home',
                        choices=['Office-Home', 'Office-31', 'Digits'])
    parser.add_argument('--domain', type=str, default='ProductToReal_World')
    parser.add_argument('--nbit', type=int, default=64,
                        choices=[16, 32, 48, 64, 96, 128])
    parser.add_argument('--seed', type=int, default=2026)

    parser.add_argument('--num_epoch', type=int, default=70)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=8e-6)
    parser.add_argument('--warmup_epochs', type=int, default=5)

    parser.add_argument('--lambda_1', type=float, default=1.0)
    parser.add_argument('--lambda_2', type=float, default=0.1)

    parser.add_argument('--ot_reg', type=float, default=0.01)
    parser.add_argument('--ot_max_iter', type=int, default=100)
    parser.add_argument('--epoch_ot_max_iter', type=int, default=30)
    parser.add_argument('--partial_capacity', type=float, default=1.2)
    parser.add_argument('--top_k_match', type=int, default=2)

    parser.add_argument('--memory_samples_per_class', type=int, default=256)

    parser.add_argument('--ema_momentum', type=float, default=0.9)
    parser.add_argument('--n_clusters', type=int, default=-1)

    parser.add_argument('--uncertainty_percentile', type=float, default=0.5)

    parser.add_argument('--cluster_temperature', type=float, default=0.1)
    parser.add_argument('--use_lr_scheduler', action='store_true')

    parser.add_argument('--mixup_alpha', type=float, default=0.2)

    parser.add_argument('--aug_noise_std', type=float, default=0.1)
    parser.add_argument('--aug_dropout', type=float, default=0.1)

    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--save_model', type=lambda x: x.lower() != 'false', default=True)
    parser.add_argument('--log_interval', type=int, default=1)
    parser.add_argument('--exp_name', type=str, default='')

    args = parser.parse_args()

    return args
