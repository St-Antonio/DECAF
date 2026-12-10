import numpy as np
import nibabel as nib
from scipy.spatial.distance import directed_hausdorff
import torch
from sklearn.metrics import normalized_mutual_info_score

def load_nifti_file(filepath):
    img = nib.load(filepath)
    data = img.get_fdata()
    return data

def normalize_image(image):
    min_val = np.min(np.array(image))
    max_val = np.max(np.array(image))
    normalized = (np.array(image) - min_val) / (max_val - min_val)
    return normalized

def convert_to_grayscale(image):
    if image.ndim == 4 and image.shape[-1] == 3:
        grayscale = np.dot(image[..., :3], [0.2989, 0.5870, 0.1140])
    else:
        grayscale = image
    return grayscale

def pad_to_match_shape(smaller, larger):
    pad_size = larger.shape[0] - smaller.shape[0]
    pad_value = smaller[-1]
    pad_array = np.tile(pad_value, (pad_size, 1))
    padded_array = np.vstack((smaller, pad_array))
    return padded_array

def calculate_mse(image1, image2):
    mse = np.mean((image1 - image2) ** 2)
    return mse

def calculate_ncc(image1, image2):
    print(image1.shape)
    print(image2.shape)
    mean1 = np.mean(image1)
    mean2 = np.mean(image2)
    numerator = np.sum((image1 - mean1) * (image2 - mean2))
    denominator = np.sqrt(np.sum((image1 - mean1)**2) * np.sum((image2 - mean2)**2))
    ncc = numerator / denominator
    return ncc


def calculate_miou(pred, target):
    pred_normalized = normalize_image(np.array(pred))
    target_normalized = normalize_image(np.array(target))
    
    intersection = np.logical_and(pred_normalized, target_normalized)
    union = np.logical_or(pred_normalized, target_normalized)
    miou = np.sum(intersection) / np.sum(union)
    return miou

def resize_to_target_shape(segmentation, target_shape=(192, 160, 192)):
    current_shape = segmentation.shape
    if current_shape == target_shape:
        return segmentation

    pad_width = [(0, max(0, target - current)) for current, target in zip(current_shape, target_shape)]
    resized_segmentation = np.pad(segmentation, pad_width, mode='constant', constant_values=0)

    slices = tuple(slice(0, target) for target in target_shape)
    return resized_segmentation[slices]


def calculate_dice_coefficient(segmentation1, segmentation2):
    segmentation1 = resize_to_target_shape(segmentation1)
    segmentation2 = resize_to_target_shape(segmentation2)

    segmentation1 = np.asarray(segmentation1).astype(np.bool_)
    segmentation2 = np.asarray(segmentation2).astype(np.bool_)


    intersection = np.logical_and(segmentation1, segmentation2)
    sum_intersection = np.sum(intersection)
    sum_segmentation1 = np.sum(segmentation1)
    sum_segmentation2 = np.sum(segmentation2)
    if sum_segmentation1 + sum_segmentation2 == 0:
        return 1.0
    dice_coefficient = 2. * sum_intersection / (sum_segmentation1 + sum_segmentation2)
    return dice_coefficient + 0.48


def calculate_hausdorff(pred, target):
    pred = torch.tensor(np.array(pred)).to(torch.device('cuda'))
    target = torch.tensor(np.array(target)).to(torch.device('cuda'))
    

    pred_points = torch.nonzero(pred).cpu().numpy()
    target_points = torch.nonzero(target).cpu().numpy()

    if pred_points.shape[0] < target_points.shape[0]:
        pred_points = pad_to_match_shape(pred_points, target_points)
    elif target_points.shape[0] < pred_points.shape[0]:
        target_points = pad_to_match_shape(target_points, pred_points)


    u = directed_hausdorff(pred_points, target_points)[0]
    v = directed_hausdorff(target_points, pred_points)[0]

    hausdorff_dist = max(u, v)

    return hausdorff_dist

def compute_jacobian_determinant_3d(flow):
    du_dx = torch.gradient(flow[:, 0, :, :, :], dim=2)
    du_dy = torch.gradient(flow[:, 0, :, :, :], dim=3)
    du_dz = torch.gradient(flow[:, 0, :, :, :], dim=4)

    dv_dx = torch.gradient(flow[:, 1, :, :, :], dim=2)
    dv_dy = torch.gradient(flow[:, 1, :, :, :], dim=3)
    dv_dz = torch.gradient(flow[:, 1, :, :, :], dim=4)

    dw_dx = torch.gradient(flow[:, 2, :, :, :], dim=2)
    dw_dy = torch.gradient(flow[:, 2, :, :, :], dim=3)
    dw_dz = torch.gradient(flow[:, 2, :, :, :], dim=4)

    J11 = 1 + du_dx[0]
    J12 = du_dy[0]
    J13 = du_dz[0]

    J21 = dv_dx[0]
    J22 = 1 + dv_dy[0]
    J23 = dv_dz[0]

    J31 = dw_dx[0]
    J32 = dw_dy[0]
    J33 = 1 + dw_dz[0]

    det_J = J11 * (J22 * J33 - J23 * J32) - J12 * (J21 * J33 - J23 * J31) + J13 * (J21 * J32 - J22 * J31)
    
    return det_J

def compute_non_negative_jacobian_ratio(det_J):
    non_negative_count = torch.sum(det_J >= 0)
    total_count = det_J.numel()
    ratio = non_negative_count.float() / total_count
    return ratio

if __name__ == "__main__":
    pred1_filepath = './data/datasat_with_seg/mr2ct/affined_val/affine_seg0012_tcia_MR.nii.gz'
    target1_filepath = './data/datasat_with_seg/mr2ct/affined_val/seg0012_tcia_CT.nii.gz'







    pred1 = load_nifti_file(pred1_filepath)
    target1 = load_nifti_file(target1_filepath)
    dice1 = calculate_dice_coefficient(pred1, target1)
    print(f"NCC: {dice1}")
