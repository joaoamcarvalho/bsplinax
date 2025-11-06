import jax.numpy as jnp


def validate_rotation_singularities(log_rotations: jnp.ndarray, safety_margin_radians: float = 0.01) -> None:
    """Check that no rotation is too far from the base rotation (near ±π singularity)."""
    norms = jnp.linalg.norm(log_rotations, axis=-1)
    max_norm = jnp.max(norms)
    if max_norm >= jnp.pi - safety_margin_radians:
        raise ValueError(
            f"Rotation too far from base frame: max norm = {max_norm:.3f} rad "
            f"(singularity at π ≈ 3.14 rad). Consider using a different base rotation."
        )
