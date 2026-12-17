"""Generate orientation batteries for the fairness benchmark and invert them.

Two batteries
-------------
1. The 48 axis-aligned orientations (signed axis permutations). These relabel and flip
   axes only, so they are exact (no interpolation) and isolate header/orientation handling.
2. Continuous SO(3) rotations (about the volume center) that require interpolation and
   probe true rotational robustness. Two variants are available:

   * voxel-space (default): the rotation is applied on the raw voxel grid. This is a
     valid stressor but, for anisotropic voxels (common in animal MRI), it is not a
     strict physical rotation.
   * world-space (``world_space=True``): the volume is first resampled to isotropic
     voxels (using the affine zooms), the physical rotation is applied there, and the
     inverse maps a predicted mask back to the original canonical grid for scoring. This
     is a true physical rotation and is the reviewer-proof variant for anisotropic data.

The contract: ``reorient_*`` returns a new NIfTI plus an inverse callable that maps a mask
predicted in the reoriented frame back to the original (canonical) frame for scoring.

The 48-orientation battery is exact regardless of spacing and is the primary fairness test.
"""
from __future__ import annotations

import itertools
from typing import Callable, Iterator, List, Optional, Tuple

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, inv_ornt_aff
from scipy import ndimage
from scipy.spatial.transform import Rotation


def all_axis_orientations() -> List[np.ndarray]:
    """Enumerate the 48 signed axis permutations as nibabel ornt arrays.

    Returns
    -------
    list of np.ndarray
        Each element has shape (3, 2): column 0 is the input axis mapped to each output
        axis, column 1 is the flip (+1 or -1). 6 permutations x 8 sign patterns = 48.
    """
    orientations: List[np.ndarray] = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            ornt = np.array([[perm[i], signs[i]] for i in range(3)], dtype=float)
            orientations.append(ornt)
    return orientations


def is_proper(ornt: np.ndarray) -> bool:
    """True when the signed axis permutation is a proper rotation (determinant +1), i.e. one of
    the 24 rotations of the cube; the other 24 of the 48 include a reflection."""
    m = np.zeros((3, 3))
    for i, (ax, sign) in enumerate(ornt):
        m[i, int(ax)] = sign
    return bool(round(np.linalg.det(m)) == 1)


def invert_ornt(ornt: np.ndarray) -> np.ndarray:
    """Return the ornt that undoes ``ornt`` (inverse signed permutation).

    Parameters
    ----------
    ornt : np.ndarray
        A (3, 2) orientation array.

    Returns
    -------
    np.ndarray
        The (3, 2) orientation that composes with ``ornt`` to the identity.
    """
    inv = np.zeros_like(ornt)
    for out_ax in range(ornt.shape[0]):
        in_ax = int(ornt[out_ax, 0])
        inv[in_ax, 0] = out_ax
        inv[in_ax, 1] = ornt[out_ax, 1]
    return inv


def reorient_axis(
    img: nib.Nifti1Image, ornt: np.ndarray
) -> Tuple[nib.Nifti1Image, Callable[[np.ndarray], np.ndarray]]:
    """Apply one of the 48 axis orientations; return the image and a data-space inverse.

    The returned image keeps a correct affine (points at the same physical location), so a
    method that reads the affine can succeed. The inverse maps a mask array from the
    reoriented data grid back to the original data grid for scoring.

    Parameters
    ----------
    img : nib.Nifti1Image
        Canonical input image.
    ornt : np.ndarray
        A (3, 2) orientation from :func:`all_axis_orientations`.

    Returns
    -------
    (nib.Nifti1Image, callable)
        The reoriented image, and ``inverse(mask_array) -> mask_array_in_original_grid``.
    """
    data = np.asanyarray(img.dataobj)
    new_data = apply_orientation(data, ornt)
    new_affine = img.affine @ inv_ornt_aff(ornt, data.shape)
    new_img = nib.Nifti1Image(new_data, new_affine, img.header)
    inv = invert_ornt(ornt)

    def inverse(mask: np.ndarray) -> np.ndarray:
        return apply_orientation(np.asarray(mask), inv)

    return new_img, inverse


def _rotation_voxel_transform(
    shape: Tuple[int, int, int], rot: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Matrix and offset for :func:`scipy.ndimage.affine_transform` rotating about center.

    Parameters
    ----------
    shape : tuple of int
        Voxel-grid shape whose center is the rotation pivot.
    rot : np.ndarray
        A (3, 3) rotation matrix expressed in voxel coordinates.

    Returns
    -------
    (np.ndarray, np.ndarray)
        The (3, 3) matrix and (3,) offset consumed by ``affine_transform`` (which maps
        output coordinates to input coordinates).
    """
    center = 0.5 * (np.array(shape) - 1.0)
    offset = center - rot @ center
    return rot, offset


def _isotropic_resample_plan(
    img: nib.Nifti1Image,
) -> Tuple[np.ndarray, Tuple[int, int, int], np.ndarray]:
    """Plan an isotropic resampling of ``img`` from its affine voxel zooms.

    The isotropic voxel size is the minimum of the three physical zooms, so no axis loses
    resolution. The plan maps output (isotropic) voxel indices to input voxel indices via
    a diagonal scale about the origin, sizing the output so the full field of view fits.

    Parameters
    ----------
    img : nib.Nifti1Image
        Image whose header zooms define the physical voxel spacing.

    Returns
    -------
    (np.ndarray, tuple of int, np.ndarray)
        ``scale`` (3,) input-voxels per output-voxel along each axis, the output
        ``iso_shape``, and the (3,) ``iso_zooms`` (equal on all axes).
    """
    zooms = np.array([float(z) for z in img.header.get_zooms()[:3]], dtype=float)
    zooms = np.where(zooms > 0.0, zooms, 1.0)
    iso = float(zooms.min())
    in_shape = np.array(img.shape[:3], dtype=float)
    # Physical extent per axis (voxel-count times spacing); output count = extent / iso.
    iso_shape = np.maximum(1, np.round(in_shape * zooms / iso).astype(int))
    scale = zooms / iso  # input voxels traversed per output voxel
    return scale, (int(iso_shape[0]), int(iso_shape[1]), int(iso_shape[2])), np.full(3, iso)


def _to_isotropic(
    data: np.ndarray, scale: np.ndarray, iso_shape: Tuple[int, int, int], order: int
) -> np.ndarray:
    """Resample ``data`` onto an isotropic grid described by a per-axis ``scale``.

    Parameters
    ----------
    data : np.ndarray
        Anisotropic input volume.
    scale : np.ndarray
        Input voxels per output voxel along each axis (from :func:`_isotropic_resample_plan`).
    iso_shape : tuple of int
        Output (isotropic) grid shape.
    order : int
        Spline interpolation order (0 = nearest for masks, 1 = linear for images).

    Returns
    -------
    np.ndarray
        The volume resampled onto the isotropic grid.
    """
    # affine_transform maps output(iso) index p -> input(orig) index p / scale, so the
    # finer iso grid (more voxels on coarse axes) samples densely from the original.
    mat = np.diag(1.0 / scale)
    return ndimage.affine_transform(
        data, mat, offset=0.0,  # pyright: ignore[reportArgumentType]
        output_shape=iso_shape, order=order, mode="constant", cval=0.0,
    )


def _from_isotropic(
    data: np.ndarray, scale: np.ndarray, out_shape: Tuple[int, int, int], order: int
) -> np.ndarray:
    """Resample an isotropic volume back onto the original anisotropic grid.

    This is the exact inverse mapping of :func:`_to_isotropic`: output (original) voxel
    index ``i`` maps to isotropic index ``i / scale``.

    Parameters
    ----------
    data : np.ndarray
        Volume on the isotropic grid.
    scale : np.ndarray
        The same per-axis scale used by :func:`_to_isotropic`.
    out_shape : tuple of int
        The original (anisotropic) grid shape to return to.
    order : int
        Spline interpolation order.

    Returns
    -------
    np.ndarray
        The volume resampled back onto the original grid.
    """
    # Exact inverse of :func:`_to_isotropic`: output(orig) index i -> input(iso) index
    # i * scale.
    mat = np.diag(scale)
    return ndimage.affine_transform(
        data, mat, offset=0.0,  # pyright: ignore[reportArgumentType]
        output_shape=out_shape, order=order, mode="constant", cval=0.0,
    )


def reorient_so3(
    img: nib.Nifti1Image,
    rotation: Rotation,
    order: int = 1,
    world_space: bool = False,
) -> Tuple[nib.Nifti1Image, Callable[[np.ndarray], np.ndarray]]:
    """Rotate the volume about its center by a proper rotation.

    In voxel space (default) the rotation is applied on the raw voxel grid. In world space
    (``world_space=True``) the volume is first resampled to isotropic voxels, then rotated,
    so that for anisotropic voxels the rotation is a true physical rotation rather than a
    voxel-index shear. In both cases the returned inverse maps a mask predicted in the
    rotated frame back to the original canonical grid for scoring.

    Parameters
    ----------
    img : nib.Nifti1Image
        Canonical input image.
    rotation : scipy.spatial.transform.Rotation
        Proper rotation to apply to the image data.
    order : int, optional
        Spline order for the image (1 = linear). Masks are always resampled with order 0
        (nearest) by the inverse callable.
    world_space : bool, optional
        If True, resample to isotropic voxels before rotating so the SO(3) stressor is a
        true physical rotation for anisotropic MRI. If False (default), rotate in voxel
        space (backward-compatible behavior).

    Returns
    -------
    (nib.Nifti1Image, callable)
        Rotated image and ``inverse(mask_array)`` that maps a predicted mask back (nearest
        neighbour) into the original canonical grid.
    """
    data = np.asanyarray(img.dataobj).astype(np.float32)
    rot = rotation.as_matrix()
    orig_shape: Tuple[int, int, int] = (
        int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
    )

    if not world_space:
        fwd_mat, fwd_off = _rotation_voxel_transform(orig_shape, rot)
        rotated = ndimage.affine_transform(
            data, fwd_mat, offset=fwd_off,  # pyright: ignore[reportArgumentType]
            order=order, mode="constant", cval=0.0,
        )
        new_img = nib.Nifti1Image(rotated, img.affine, img.header)
        inv_mat, inv_off = _rotation_voxel_transform(orig_shape, rot.T)

        def inverse(mask: np.ndarray) -> np.ndarray:
            return ndimage.affine_transform(
                np.asarray(mask).astype(np.float32),
                inv_mat,
                offset=inv_off,  # pyright: ignore[reportArgumentType]
                order=0,
                mode="constant",
                cval=0.0,
            ) > 0.5

        return new_img, inverse

    # World-space path: image (voxels) -> isotropic -> physical rotation -> rotated iso img.
    scale, iso_shape, iso_zooms = _isotropic_resample_plan(img)
    iso_data = _to_isotropic(data, scale, iso_shape, order=order)
    fwd_mat, fwd_off = _rotation_voxel_transform(iso_shape, rot)
    rotated_iso = ndimage.affine_transform(
        iso_data, fwd_mat, offset=fwd_off,  # pyright: ignore[reportArgumentType]
        order=order, mode="constant", cval=0.0,
    )
    # Build an isotropic affine so the emitted image still points at a sane physical frame.
    iso_affine = img.affine.copy()
    src_zooms = np.array([float(z) for z in img.header.get_zooms()[:3]], dtype=float)
    src_zooms = np.where(src_zooms > 0.0, src_zooms, 1.0)
    iso_affine[:3, :3] = img.affine[:3, :3] @ np.diag(1.0 / src_zooms) @ np.diag(iso_zooms)
    new_img = nib.Nifti1Image(rotated_iso, iso_affine)
    new_img.header.set_zooms(tuple(float(z) for z in iso_zooms))

    inv_mat, inv_off = _rotation_voxel_transform(iso_shape, rot.T)

    def inverse(mask: np.ndarray) -> np.ndarray:
        # rotated-iso mask -> un-rotate on iso grid -> resample back to anisotropic grid.
        m = np.asarray(mask).astype(np.float32)
        un_rot = ndimage.affine_transform(
            m, inv_mat, offset=inv_off,  # pyright: ignore[reportArgumentType]
            order=0, mode="constant", cval=0.0,
        )
        back = _from_isotropic(un_rot, scale, orig_shape, order=0)
        return back > 0.5

    return new_img, inverse


def sampled_so3_rotations(seed: int, n: int = 24) -> Iterator[Tuple[float, Rotation]]:
    """Yield (angle_deg, rotation) pairs spanning angle bins, plus the identity.

    Parameters
    ----------
    seed : int
        Deterministic seed (pass it in; do not rely on global RNG state).
    n : int, optional
        Number of non-identity rotations to sample across bins 15..180 deg.

    Yields
    ------
    (float, Rotation)
        Rotation angle in degrees and the corresponding proper rotation. The first pair is
        the identity (0.0 deg).
    """
    rng = np.random.default_rng(seed)
    yield 0.0, Rotation.identity()
    angle_bins = np.linspace(15.0, 180.0, num=n)
    for angle in angle_bins:
        axis = rng.normal(size=3)
        axis = axis / np.linalg.norm(axis)
        yield float(angle), Rotation.from_rotvec(np.deg2rad(angle) * axis)


def _dice_fn() -> Callable[[np.ndarray, np.ndarray], float]:
    """Return the ``dice`` function, importing metrics as package or sibling module.

    Returns
    -------
    callable
        The ``dice(pred, gt) -> float`` function from the metrics module.
    """
    try:
        from . import metrics  # type: ignore  # when harness is imported as a package
    except ImportError:
        import metrics  # type: ignore  # when harness/ is on sys.path (run_method.py)
    return metrics.dice


def resample_control_dice(
    img: nib.Nifti1Image,
    rotation: Rotation,
    control_mask: Optional[np.ndarray] = None,
    world_space: bool = False,
) -> float:
    """Interpolation-ceiling control: rotate a control field and back, report self-Dice.

    Rotating and then inverse-rotating a binary field loses a little mass to interpolation.
    This returns the Dice of that round trip, bounding how much of any SO(3) Dice drop is
    interpolation rather than method failure.

    By default the control field is the image foreground (``dataobj > 0``), which includes
    skull. Passing the ground-truth brain mask as ``control_mask`` gives a tighter, more
    honest interpolation ceiling for the brain region actually being scored.

    Parameters
    ----------
    img : nib.Nifti1Image
        Image supplying the affine/header (and the default foreground control field).
    rotation : scipy.spatial.transform.Rotation
        Rotation to round-trip through.
    control_mask : np.ndarray, optional
        Binary control field to round-trip instead of the image foreground. Use the GT
        brain mask for a tighter ceiling. Must share the image's voxel grid.
    world_space : bool, optional
        If True, run the round trip through the world-space (isotropic) rotation path so
        the ceiling matches a world-space SO(3) battery. If False (default), use the
        voxel-space path.

    Returns
    -------
    float
        Self-Dice of the round-tripped control field (1.0 is a lossless round trip).
    """
    dice = _dice_fn()
    if control_mask is None:
        field = (np.asanyarray(img.dataobj) > 0).astype(np.float32)
    else:
        field = (np.asarray(control_mask) > 0.5).astype(np.float32)
    tmp = nib.Nifti1Image(field, img.affine, img.header)
    rotated_img, inverse = reorient_so3(tmp, rotation, order=0, world_space=world_space)
    back = inverse(np.asanyarray(rotated_img.dataobj) > 0.5)
    return dice(back, field > 0.5)
