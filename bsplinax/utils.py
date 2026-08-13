import jax
import jax.numpy as jnp
import torch
import numpy as np


def to_torch(x):
    # convert jax/numpy array to torch tensor (float32)
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def to_jax(tensor):
    # convert torch tensor to jax array
    # ensure tensor is on CPU and converted to numpy first
    return jnp.array(tensor.detach().cpu().numpy())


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


def validate_rotation_singularities(log_rotations: jnp.ndarray, safety_margin_radians: float = 0.01) -> None:
    """Check that no rotation is too far from the base rotation (near ±π singularity)."""
    norms = jnp.linalg.norm(log_rotations, axis=-1)
    max_norm = jnp.max(norms)
    if max_norm >= jnp.pi - safety_margin_radians:
        raise ValueError(
            f"Rotation too far from base frame: max norm = {max_norm:.3f} rad "
            f"(singularity at π ≈ 3.14 rad). Consider using a different base rotation."
        )


def rotmat_to_rot6d(R):
    """
    Converts a 3x3 rotation matrix to a 6D continuous representation.
    """
    # R is a jax.numpy array of shape (..., 3, 3)
    c1 = R[..., :, 0]
    c2 = R[..., :, 1]
    r6d = jnp.concatenate([c1, c2], axis=-1)
    return r6d


@jax.jit
def rot6d_to_rotmat(r6d: jnp.ndarray) -> jnp.ndarray:
    """
    Converts a 6D continuous representation to a 3x3 rotation matrix
    using the Gram-Schmidt process with numerical stability.
    """
    # Define a small epsilon locally within the function
    EPS = 1e-6

    # r6d is a jax.numpy array of shape (..., 6)
    a1 = r6d[..., :3]
    a2 = r6d[..., 3:]

    # Normalize the first vector, adding EPS for stability
    norm1 = jnp.linalg.norm(a1, axis=-1, keepdims=True)
    b1 = a1 / (norm1 + EPS)

    # Orthogonalize the second vector
    # dot product of a2 and b1
    dot_prod = jnp.sum(a2 * b1, axis=-1, keepdims=True)
    b2 = a2 - dot_prod * b1

    # Normalize the orthogonalized second vector, adding EPS for stability
    norm2 = jnp.linalg.norm(b2, axis=-1, keepdims=True)
    b2 = b2 / (norm2 + EPS)

    # Compute the third vector as the cross product of the first two
    b3 = jnp.cross(b1, b2, axis=-1)

    # Stack the vectors into a 3x3 rotation matrix
    R = jnp.stack([b1, b2, b3], axis=-1)  # Shape (..., 3, 3)
    return R
