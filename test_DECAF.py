import torch.utils.data
import torch
import numpy as np
import time
import os
from dataloader import tensor_to_nii, get_nii_info, fea2nii
from model_ModalityDecode import DRPDnet
from losses import dicegup, jacobian_determinant_gpu, compute_robust_hausdorff, compute_surface_distances
from functions import SpatialTransformer2
from dataloader import GetLoader_Brats2018, GetLoader_SRreg
import matplotlib.pyplot as plt
import utils.surface_distance.metrics as metrics


def comput_fig(img, root_dir, model_name, vol_size=(160, 192, 128), ax='axial'):
    fig = plt.figure(figsize=(12, 12), dpi=300)
    if ax == 'axial':
        start, end = vol_size[0] // 2 - 8, vol_size[0] // 2 + 8
        img = img.detach().cpu().numpy()[0, 0, start:end, :, :]
        for i in range(img.shape[0]):
            plt.subplot(4, 4, i + 1)
            plt.axis('off')
            plt.imshow(img[i, :, :], cmap='gray')

    elif ax == 'coronal':
        start, end = vol_size[2] // 2 - 8, vol_size[2] // 2 + 8
        img = img.detach().cpu().numpy()[0, 0, :, :, start:end]
        for i in range(img.shape[2]):
            plt.subplot(4, 4, i + 1)
            plt.axis('off')
            plt.imshow(img[:, :, i], cmap='gray')

    else:
        start, end = vol_size[1] // 2 - 8, vol_size[1] // 2 + 8
        img = img.detach().cpu().numpy()[0, 0, :, start:end, :]
        for i in range(img.shape[1]):
            plt.subplot(4, 4, i + 1)
            plt.axis('off')
            plt.imshow(img[:, i, :], cmap='gray')

    fig.subplots_adjust(wspace=0.1, hspace=0.1)
    plt.savefig(root_dir + model_name + "/warped_grid.png", dpi=600)
    return fig


def mk_grid_img(grid_step, line_thickness=1, grid_sz=(160, 192, 224), ax='axial'):
    grid_img = np.zeros(grid_sz)
    if ax == 'axial':
        for j in range(0, grid_img.shape[1], grid_step):
            grid_img[:, j + line_thickness - 1, :] = 1
        for i in range(0, grid_img.shape[2], grid_step):
            grid_img[:, :, i + line_thickness - 1] = 1
    elif ax == 'coronal':
        for j in range(0, grid_img.shape[0], grid_step):
            grid_img[j + line_thickness - 1, :, :] = 1
        for i in range(0, grid_img.shape[1], grid_step):
            grid_img[:, i + line_thickness - 1, :] = 1
    else:
        for j in range(0, grid_img.shape[0], grid_step):
            grid_img[j + line_thickness - 1, :, :] = 1
        for i in range(0, grid_img.shape[2], grid_step):
            grid_img[:, :, i + line_thickness - 1] = 1
    grid_img = grid_img[None, None, ...]
    grid_img = torch.from_numpy(grid_img).cuda()
    return grid_img


def test_all(model_path, file_path, ckpt, vol_size, cls_num, save_output=False, output_idx=0):
    model_name = 'DECAF'
    root_dir = r'D:\PycharmProjects\multi-modal-reg\muti_modal_reg\muti_modal_reg\results\visual\SR_Reg(warped_flow)\\'
    net = DRPDnet(vol_size).cuda()
    stn = SpatialTransformer2().cuda()

    dataset_target = GetLoader_Brats2018(file_path, vol_size)
    dataloader_target = torch.utils.data.DataLoader(dataset=dataset_target, batch_size=1)
    checkpoint = torch.load(os.path.join(model_path, ckpt))
    net.load_state_dict(checkpoint['model_state_dict'])
    net.eval()

    njd_mean = []
    njd_std = []
    hd95_result = []
    dice_result = []
    time_result = []
    assd_results = []

    len_dataloader = len(dataloader_target)
    data_target_iter = iter(dataloader_target)

    with torch.no_grad():
        for i in range(len_dataloader):
            data_target = data_target_iter.__next__()
            fixed, moving, fixed_seg, moving_seg = data_target

            fixed = torch.unsqueeze(fixed, dim=0)
            moving = torch.unsqueeze(moving, dim=0)
            fixed_seg = torch.unsqueeze(fixed_seg, dim=0)
            moving_seg = torch.unsqueeze(moving_seg, dim=0)

            net.zero_grad()
            start_time = time.perf_counter()
            flow, flow_m, warped, warped_m, fix_s1, mov_s1, fix_m1, mov_m1 = net(fixed, moving, 'test', 0, 0)

            end_time = time.perf_counter()
            time_result.append(end_time - start_time)

            njd = jacobian_determinant_gpu(flow.permute(0, 1, 4, 3, 2)).cpu().numpy()
            njd_mean.append(np.mean(njd < 0))
            njd_std.append(np.std(njd))
            warped_seg = stn(moving_seg, flow, mode='nearest')[0, 0, :, :, :]
            fixed_seg = fixed_seg[0, 0, :, :, :]
            dice_score_reg = dicegup(warped_seg, fixed_seg)
            dice_score_reg = dice_score_reg.cpu().numpy()
            dice_result.append(dice_score_reg)

            if save_output and i == output_idx:

                warped = warped.squeeze()
                warped_seg = warped_seg.squeeze()
                flow = flow.squeeze()
                tensor_to_nii(warped_seg, root_dir + model_name + '/' + model_name + '_warped_seg.nii.gz')
                tensor_to_nii(warped, root_dir + model_name + '/' + model_name + '_warped.nii.gz')
                print(dice_score_reg)

                dvf = flow.permute(1, 2, 3, 0).cpu().numpy()
                for i in range(3):
                    dvf[:, :, :, i] = 255 * ((dvf[:, :, :, i] - np.min(dvf[:, :, :, i])) / (np.max(dvf[:, :, :, i]) - np.min(dvf[:, :, :, i])))
                dvf = dvf.astype(np.uint8)
                slice_idx = [vol_size[0] // 2, vol_size[1] // 2, vol_size[2] // 2]

                plt.imsave(root_dir + model_name + "/dvf_m_axial.png", dvf[slice_idx[0], ...])
                plt.imsave(root_dir + model_name + "/dvf_m_sagittal.png", dvf[:, slice_idx[1], :, :])
                plt.imsave(root_dir + model_name + "/dvf_m_coronal.png", dvf[:, :, slice_idx[2], :])

                grid_img = mk_grid_img(8, 1, vol_size, ax='sagittal')
                def_grid = stn(grid_img.float(), flow[None, ...].cuda())
                comput_fig(def_grid, root_dir, model_name, vol_size, ax='sagittal')

            warped_seg = warped_seg.cpu().numpy()
            fixed_seg = fixed_seg.cpu().numpy()
            count = 0
            hd95 = 0
            for i in range(1, cls_num):
                if ((fixed_seg == i).sum() == 0) or ((warped_seg == i).sum() == 0):
                    continue
                hd95 += compute_robust_hausdorff(compute_surface_distances((fixed_seg == i), (warped_seg == i), np.ones(3)), 95.)
                count += 1
            hd95 /= count
            hd95_result.append(hd95)

            assd_all = 0
            for i in range(1, cls_num):
                if ((fixed_seg == i).sum() == 0) or ((warped_seg == i).sum() == 0):
                    continue
                surface_distances = metrics.compute_surface_distances((fixed_seg == i), (warped_seg == i), spacing_mm=(1.0, 1.0, 1.0))
                assd = metrics.compute_average_surface_distance(surface_distances)
                assd_all += (assd[0] + assd[1]) / 2.0
            assd_all /= count
            assd_results.append(assd_all)


if __name__ == '__main__':
    vol_size, cls_num = [160, 192, 128], 5

    model_path = 'D:/PycharmProjects/DECAF/DECAF/ckpt/BraTS2018'
    ckpt_name = 'DECAF.pth'

    test_path = r"D:\PycharmProjects\multi-modal-reg\muti_modal_reg\muti_modal_reg\data\BraTS2018_test.txt"

    idx_num = 10
    test_all(model_path, test_path, ckpt_name, vol_size, cls_num, save_output=False, output_idx=idx_num)
