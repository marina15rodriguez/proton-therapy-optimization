"""DICOM loading and CT visualization utilities."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pydicom


def load_dicom_volume(path_to_dicom):
    """Load and sort DICOM slices from a directory. Returns (volume_hu, voxel_spacing)."""
    dicom_files = [
        pydicom.dcmread(os.path.join(path_to_dicom, f))
        for f in os.listdir(path_to_dicom)
        if f.endswith(".dcm")
    ]
    dicom_files.sort(key=lambda d: float(d.ImagePositionPatient[2]))

    rescale_slope = float(dicom_files[0].RescaleSlope)
    rescale_intercept = float(dicom_files[0].RescaleIntercept)
    spacing_xy = dicom_files[0].PixelSpacing
    thickness_z = float(dicom_files[0].SliceThickness)
    voxel_spacing = [thickness_z] + list(spacing_xy)

    volume_raw = np.stack([d.pixel_array for d in dicom_files]).astype(np.int16)
    volume_hu = volume_raw * rescale_slope + rescale_intercept

    print(f"Pixel spacing (Y, X) [mm]: {spacing_xy}")
    print(f"Slice thickness (Z) [mm]: {thickness_z}")
    print(f"Volume shape (Z, Y, X): {volume_hu.shape}")

    return volume_hu, voxel_spacing


def plot_multiplanar(volume_hu, voxel_spacing):
    """Plot axial, coronal and sagittal views of a CT volume."""
    idx_axial = volume_hu.shape[0] // 2
    idx_coronal = volume_hu.shape[1] // 2
    idx_sagittal = volume_hu.shape[2] // 2

    view_axial = volume_hu[idx_axial, :, :]
    view_coronal = np.flipud(volume_hu[:, idx_coronal, :])
    view_sagittal = np.flipud(volume_hu[:, :, idx_sagittal])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(view_axial, cmap="gray", aspect=voxel_spacing[1] / voxel_spacing[2])
    axes[0].set_title("Axial slice")
    axes[1].imshow(view_coronal, cmap="gray", aspect=voxel_spacing[0] / voxel_spacing[2])
    axes[1].set_title("Coronal slice")
    axes[2].imshow(view_sagittal, cmap="gray", aspect=voxel_spacing[0] / voxel_spacing[1])
    axes[2].set_title("Sagittal slice")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("results/multiplanar.png")
    plt.close()


def plot_organ_overlays(ct_slice, rtstructs):
    """Overlay organ contours on a CT slice."""
    colors = ["r", "g", "b", "c", "m", "y"]
    organ_names = [k for k in rtstructs.files if k != "allow_pickle"]

    plt.figure(figsize=(8, 8))
    plt.imshow(np.clip(ct_slice, -1000, 1000), cmap="gray", vmin=-1000, vmax=1000)
    for i, organ in enumerate(organ_names):
        mask = rtstructs[organ]
        if mask.ndim == 2 and np.any(mask):
            plt.contour(mask, levels=[0.5], colors=[colors[i % len(colors)]], linewidths=1.5)
            plt.text(10, 20 + i * 20, organ, color=colors[i % len(colors)], fontsize=12)
    plt.title("Organ segmentations overlaid on CT")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig("results/organ_overlays.png")
    plt.close()


def plot_beamlets(ct_slice, beamlets, ctv_mask, beamlet_indices, title, output_path):
    """Overlay selected beamlets on CT slice with CTV contour."""
    expected_size = ct_slice.size
    fig, axs = plt.subplots(1, len(beamlet_indices), figsize=(20, 5))
    for i, idx in enumerate(beamlet_indices):
        beamlet_flat = beamlets[:, idx]
        if beamlet_flat.size == expected_size:
            beamlet_2d = beamlet_flat.reshape(ct_slice.shape)
        elif beamlet_flat.size < expected_size:
            padded = np.pad(beamlet_flat, (0, expected_size - beamlet_flat.size))
            beamlet_2d = padded.reshape(ct_slice.shape)
        else:
            beamlet_2d = np.resize(beamlet_flat, ct_slice.shape)
        axs[i].imshow(ct_slice, cmap="gray", vmin=-1000, vmax=1000)
        axs[i].imshow(beamlet_2d, cmap="jet", alpha=0.5)
        axs[i].contour(ctv_mask, levels=[0.5], colors="r", linewidths=1.2)
        axs[i].set_title(f"Beamlet {idx}")
        axs[i].axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
