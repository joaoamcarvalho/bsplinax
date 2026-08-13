import torch


def linear_regression(A: torch.Tensor, B: torch.Tensor, rcond=None, driver=None):
    """
    Minimal-norm solution of A * x = B
    Use torch.linalg.lstsq on GPU if A is well-defined
    else try on CPU with SVD method
    """

    # Try cuda

    # Minimal-norm solution of A * x = B
    # Use QR, assume A is full rank
    x = torch.linalg.lstsq(A, B, rcond=None, driver="gels").solution

    # fallback to cpu with SVD
    if torch.isnan(x).any() or torch.isinf(x).any():
        device = x.device
        # fallback to SVD in this case as A_sub is ill-defined
        x = torch.linalg.lstsq(A.cpu(), B.cpu(), rcond=None, driver="gelsd").solution
        assert not torch.isnan(x).any() or torch.isinf(x).any(), "torch lstq is causing Nans or infs"
        x = x.to(device)
    return x


def assert_batch_shape(name: str, x: torch.Tensor, batch_shape):
    """
    Checks whether leading dimensions matches the batch shape
    """
    assert tuple(x.shape[: len(batch_shape)]) == batch_shape, (
        f"{name} batch dims {x.shape[: len(batch_shape)]} do not match the batch_shape {batch_shape}"
    )
