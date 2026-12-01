import jax
import jax.numpy as jnp

def sample_pair(seed, shape):
    """Return (a, b): two different standard-normal arrays of `shape`,
    drawn from two subkeys split off PRNGKey(seed)."""

    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)
    a = jax.random.normal(k1, shape)
    b = jax.random.normal(k2, shape)
    return a, b