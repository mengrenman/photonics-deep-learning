"""Active Cartesian actions on polar electric and axial magnetic fields.

All coordinates use the wavelength units of the analytical notebooks. The
callable passed to ``transform_maxwell`` returns normalized complex E and H
vectors with Cartesian components on its last axis.
"""

import numpy as np


def rotation_z(angle):
    """Return the active right-handed rotation about the positive z axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


MIRROR_Y = np.diag([1.0, -1.0, 1.0])


def transform_maxwell(field, points, matrix):
    """Evaluate a physically transformed field at fixed observation points.

    For an orthogonal Q, E'(x)=Q E(Q^-1 x) and
    H'(x)=det(Q) Q H(Q^-1 x). Points and vectors are stored as rows;
    hence the argument uses ``points @ Q`` and components use ``Q.T``.
    The same action must also be applied to sources and material tensors
    when they are not invariant under Q.
    """
    q = np.asarray(matrix, dtype=float)
    if q.shape != (3, 3) or not np.allclose(q.T @ q, np.eye(3), rtol=0, atol=1e-13):
        raise ValueError("The spatial transformation must be an orthogonal 3 by 3 matrix.")
    e, h = field(np.asarray(points, dtype=float) @ q)
    return np.asarray(e) @ q.T, np.linalg.det(q) * (np.asarray(h) @ q.T)


def te01_cartesian(mode, points):
    """Evaluate the matched TE01 mode as full Cartesian vectors, including z phase."""
    xyz = np.asarray(points, dtype=float)
    radius = np.hypot(xyz[..., 0], xyz[..., 1])
    cos_phi = np.divide(xyz[..., 0], radius, out=np.ones_like(radius), where=radius > 0)
    sin_phi = np.divide(xyz[..., 1], radius, out=np.zeros_like(radius), where=radius > 0)
    hz, ephi, hr = mode.fields(radius)
    phase = np.exp(1j * mode.beta * xyz[..., 2])
    zeros = np.zeros_like(hz)
    e = np.stack((-ephi*sin_phi, ephi*cos_phi, zeros), axis=-1)
    h = np.stack((hr*cos_phi, hr*sin_phi, hz), axis=-1)
    return e * phase[..., None], h * phase[..., None]
