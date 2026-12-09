"""Resolve accelerator placement consistently for training and evaluation."""
import torch


def resolve_device(args):
    """Honor explicit placement, including the historical CPU-only flag."""
    requested = getattr(args, 'device', None)
    if requested is None:
        requested = 'auto' if getattr(args, 'cuda', True) else 'cpu'
    if requested == 'cpu':
        return torch.device('cpu')
    if requested not in ('auto', 'cuda'):
        raise ValueError(f'Unknown policy device {requested!r}')
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    if requested == 'cuda':
        raise RuntimeError('--device cuda requires an available CUDA device')
    return torch.device('cpu')


def rollout_backend(args):
    radio_device = getattr(args, 'paper_radio_device', 'numpy')
    if radio_device == 'numpy':
        return args.vec_env
    if args.radio_model != 'paper' or args.action_space != 'discrete':
        raise ValueError('--paper_radio_device requires the discrete paper radio model')
    if radio_device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('--paper_radio_device cuda requires an available CUDA device')
        if args.vec_env == 'subproc' and args.n_rollout_threads > 1:
            raise ValueError('Use --vec_env dummy for a single CUDA radio process, or use a CPU radio with subproc')
        return 'dummy'
    return args.vec_env
