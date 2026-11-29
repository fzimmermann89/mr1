"""Rotations of a block's gradients in Pulseq's conventions, as `mr2.data.Rotation`.

Pulseq orders axes (x, y, z) and quaternions (w, x, y, z); mr2 orders them (z, y, x) and (z, y, x, w).
"""

from __future__ import annotations

from collections.abc import Sequence as SequenceType

import torch
from mr2.data import Rotation

from mr1.seq.events import Scalar


def make_rotation(
    *,
    phi: Scalar | None = None,
    theta: Scalar | None = None,
    axis: torch.Tensor | SequenceType[float] | None = None,
    angle: Scalar | None = None,
    quaternion: torch.Tensor | SequenceType[float] | None = None,
    rot_matrix: torch.Tensor | SequenceType[SequenceType[float]] | None = None,
) -> Rotation:
    """Make the rotation of a block's gradients, like MATLAB's ``mr.makeRotation``.

    Add the result to a block (`Sequence.add_block` or `Block`), and the scanner plays the
    block's gradients rotated: Pulseq's rotation extension. Give exactly one of the forms below; vectors,
    matrices and quaternions are in Pulseq's (x, y, z) axis order, while the returned `mr2.data.Rotation`
    uses mr2's (z, y, x) order. An `mr2.data.Rotation` can also be added to a block directly.

    Parameters
    ----------
    phi, theta
        Right-handed rotation by `phi` [rad] about z after a rotation by `theta` [rad] about y.
    axis, angle
        Right-handed rotation by `angle` [rad] about the axis (x, y, z), which need not be normalized.
    quaternion
        Quaternion (w, x, y, z); normalized.
    rot_matrix
        Proper rotation matrix in (x, y, z) order.

    Returns
    -------
        The rotation.
    """
    forms = (phi is not None or theta is not None, axis is not None or angle is not None, quaternion is not None,
             rot_matrix is not None)  # fmt: skip
    if sum(forms) != 1:
        raise ValueError('Give exactly one of phi (and theta), axis and angle, quaternion or rot_matrix')
    if rot_matrix is not None:
        matrix = torch.as_tensor(rot_matrix, dtype=torch.float64)
        if matrix.shape != (3, 3) or not torch.isfinite(matrix).all():
            raise ValueError(f'The rotation matrix must be a finite 3x3 matrix, got shape {tuple(matrix.shape)}')
        if not torch.allclose(
            matrix @ matrix.T, torch.eye(3, dtype=torch.float64, device=matrix.device), atol=1e-6, rtol=0
        ):
            raise ValueError('The rotation matrix is not orthogonal')
        if abs(float(torch.linalg.det(matrix)) - 1) > 1e-6:
            raise ValueError('The rotation matrix has determinant -1, an improper rotation')
        return Rotation.from_matrix(matrix.flip(0).flip(1))
    if quaternion is not None:
        q = torch.as_tensor(quaternion, dtype=torch.float64).flatten()
        if q.numel() != 4 or not torch.isfinite(q).all() or not torch.linalg.vector_norm(q) > 0:
            raise ValueError('The quaternion must be 4 finite values (w, x, y, z), not all zero')
    elif phi is None and theta is not None:
        raise ValueError('theta needs phi')
    elif phi is not None:
        phi = torch.as_tensor(phi, dtype=torch.float64)
        theta = torch.as_tensor(0.0 if theta is None else theta, dtype=torch.float64, device=phi.device)
        if not (torch.isfinite(phi).all() and torch.isfinite(theta).all()):
            raise ValueError('Rotation angles must be finite')
        cz, sz, cy, sy = torch.cos(phi / 2), torch.sin(phi / 2), torch.cos(theta / 2), torch.sin(theta / 2)
        q = torch.stack([cz * cy, -sz * sy, cz * sy, sz * cy])  # Rz(phi) Ry(theta)
    else:
        if axis is None or angle is None:
            raise ValueError('axis and angle go together')
        direction = torch.as_tensor(axis, dtype=torch.float64).flatten()
        angle = torch.as_tensor(angle, dtype=torch.float64, device=direction.device)
        norm = torch.linalg.vector_norm(direction)
        if direction.numel() != 3 or not torch.isfinite(norm) or not norm > 0:
            raise ValueError('The axis must be 3 finite values, not all zero')
        if not torch.isfinite(angle).all():
            raise ValueError('The rotation angle must be finite')
        q = torch.cat([torch.cos(angle / 2).reshape(1), torch.sin(angle / 2) * direction / norm])
    return quaternion_to_rotation(q)


def quaternion_to_rotation(quaternion: torch.Tensor) -> Rotation:
    """Get the rotation of a Pulseq quaternion (w, x, y, z).

    mr2 orders quaternions (z, y, x, w); reversing the axes is a reflection, so the vector part changes sign.
    """
    w, x, y, z = quaternion
    return Rotation.from_quat(torch.stack([-z, -y, -x, w]))


def rotation_to_quaternion(rotation: Rotation) -> tuple[float, float, float, float]:
    """Get the Pulseq quaternion (w, x, y, z) of a rotation, with w >= 0."""
    z, y, x, w = rotation.as_quat(canonical=True).detach().to(torch.float64).reshape(4).tolist()
    return w, -x, -y, -z
