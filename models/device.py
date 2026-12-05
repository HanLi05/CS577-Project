"""Choose the torch device for neural training and encoding."""


def resolve_device(name='auto'):
    """'auto' uses CUDA when available, otherwise CPU; explicit CUDA requests must be satisfiable."""
    import torch
    name = (name or 'auto').lower()
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError(f'Requested {name}, but torch cannot see a CUDA GPU')
    if device.type not in {'cpu', 'cuda'}:
        raise ValueError('device must be auto, cpu, cuda or cuda:N')
    return device


def describe_device(device):
    import torch
    if device.type == 'cuda':
        return dict(device=str(device), gpu=torch.cuda.get_device_name(device), torch=torch.__version__,
                    cuda=torch.version.cuda)
    return dict(device='cpu', torch=torch.__version__)
