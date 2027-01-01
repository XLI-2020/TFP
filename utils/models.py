def model_size_mb(model):
    """Size of a PyTorch model's parameters and buffers in MB."""
    tensors = [*model.parameters(), *model.buffers()]
    return sum(t.nelement() * t.element_size() for t in tensors) / 1024 ** 2
