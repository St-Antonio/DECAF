import torch.optim as optim
import torch.utils.data
import numpy as np
import time
import os
import nibabel as nib
import SimpleITK as sitk
from functions import SpatialTransformer2

from dataloader import GetLoader_SRreg, GetLoader_Brats2018
from model_ModalityDecode import DRPDnet, CrossEntropySoftTarget
from losses import MINDSSCLoss, Grad, dicegup, mask_to_one_hot, compute_per_channel_dice, ncc_loss
torch.backends.cudnn.benchmark = True


def save_tensor_as_nii(tensor, filename):
    np_tensor = tensor.cpu().detach().numpy()
    nii_img = nib.Nifti1Image(np_tensor, np.eye(4))
    nib.save(nii_img, filename)


if __name__ == '__main__':
    train_file_path = r"D:\PycharmProjects\multi-modal-reg\muti_modal_reg\muti_modal_reg\data\BraTS2018_train.txt"
    val_file_path = r"D:\PycharmProjects\multi-modal-reg\muti_modal_reg\muti_modal_reg\data\BraTS2018_valid.txt"

    lr = 1e-4
    batch = 1
    n_epoch = 300
    weight = [1, 0.5, 0.5]

    vol_size, cls_num = [160, 192, 128], 5

    model_path = r'D:\PycharmProjects\DECAF\DECAF\ckpt\\'

    dataset_target = GetLoader_SRreg(train_file_path, vol_size)
    dataset_val = GetLoader_SRreg(val_file_path, vol_size)
    dataloader_target = torch.utils.data.DataLoader(dataset=dataset_target, batch_size=batch)
    dataloader_val = torch.utils.data.DataLoader(dataset=dataset_val, batch_size=batch)

    net = DRPDnet(vol_size).cuda()
    stn = SpatialTransformer2().cuda()

    optimizer = optim.Adam(net.parameters(), lr=lr)

    image_loss_func1 = MINDSSCLoss()
    image_loss_func2 = ncc_loss

    flow_loss_func = Grad('l2')
    domain_loss = CrossEntropySoftTarget()
    best_val = 0.0

    epoch_last = 0

    net.train()
    frezen = True
    for epoch in range(epoch_last, n_epoch):
        epoch_start_time = time.time()

        len_dataloader = len(dataloader_target)
        len_val_dataloader = len(dataloader_val)
        data_target_iter = iter(dataloader_target)
        val_data_iter = iter(dataloader_val)

        epoch_sim_loss = []
        epoch_grad_loss = []
        epoch_domain_loss = []
        epoch_total_loss = []

        for i in range(len_dataloader):
            p = float(i + epoch * len_dataloader) / n_epoch / len_dataloader
            alpha = 1.0 - 0.5 * p

            data_target = data_target_iter.__next__()
            fixed, moving, fixed_seg, moving_seg = data_target

            fixed = torch.unsqueeze(fixed, dim=0)
            moving = torch.unsqueeze(moving, dim=0)
            fixed_seg = torch.unsqueeze(fixed_seg, dim=0)
            moving_seg = torch.unsqueeze(moving_seg, dim=0)
            fixed_seg_onehot = mask_to_one_hot(fixed_seg, cls_num)
            moving_seg_onehot = mask_to_one_hot(moving_seg, cls_num)

            domain_label_fixed = torch.tensor([0, 1.0], dtype=torch.float, device='cuda')
            domain_label_moving = torch.tensor([1.0, 0], dtype=torch.float, device='cuda')
            domain_label_mid = torch.tensor([0.5, 0.5], dtype=torch.float, device='cuda')

            flow_s, flow_m, warped_us_s, warped_us_m, \
                f_pre_s1, f_pre_m1, f_pre_s2, f_pre_m2, f_pre_s3, f_pre_m3, f_pre_s4, f_pre_m4, f_pre_s5, f_pre_m5, \
                m_pre_s1, m_pre_m1, m_pre_s2, m_pre_m2, m_pre_s3, m_pre_m3, m_pre_s4, m_pre_m4, m_pre_s5, m_pre_m5 = net(fixed, moving, 'train', epoch, alpha)

            err_img_structure = image_loss_func1(fixed, warped_us_s) * weight[0]
            err_img_modality = image_loss_func2(moving, warped_us_m) * weight[0]

            err_img = err_img_structure + err_img_modality
            err_flow = (flow_loss_func(flow_s) + flow_loss_func(flow_m)) * weight[1]

            warped_seg_onehot = stn(moving_seg_onehot, flow_s)
            err_dice = compute_per_channel_dice(warped_seg_onehot, fixed_seg_onehot, cls_num) * weight[1]

            err_s_fix1 = domain_loss(f_pre_s1, domain_label_mid)
            err_m_fix1 = domain_loss(f_pre_m1, domain_label_fixed)
            err_s_mov1 = domain_loss(m_pre_s1, domain_label_mid)
            err_m_mov1 = domain_loss(m_pre_m1, domain_label_moving)

            err_s_fix2 = domain_loss(f_pre_s2, domain_label_mid)
            err_m_fix2 = domain_loss(f_pre_m2, domain_label_fixed)
            err_s_mov2 = domain_loss(m_pre_s2, domain_label_mid)
            err_m_mov2 = domain_loss(m_pre_m2, domain_label_moving)

            err_s_fix3 = domain_loss(f_pre_s3, domain_label_mid)
            err_m_fix3 = domain_loss(f_pre_m3, domain_label_fixed)
            err_s_mov3 = domain_loss(m_pre_s3, domain_label_mid)
            err_m_mov3 = domain_loss(m_pre_m3, domain_label_moving)

            err_s_fix4 = domain_loss(f_pre_s4, domain_label_mid)
            err_m_fix4 = domain_loss(f_pre_m4, domain_label_fixed)
            err_s_mov4 = domain_loss(m_pre_s4, domain_label_mid)
            err_m_mov4 = domain_loss(m_pre_m4, domain_label_moving)

            err_s_fix5 = domain_loss(f_pre_s5, domain_label_mid)
            err_m_fix5 = domain_loss(f_pre_m5, domain_label_fixed)
            err_s_mov5 = domain_loss(m_pre_s5, domain_label_mid)
            err_m_mov5 = domain_loss(m_pre_m5, domain_label_moving)

            err_domain = (
                         err_s_fix1 + err_m_fix1 + err_s_mov1 + err_m_mov1 +
                         err_s_fix2 + err_m_fix2 + err_s_mov2 + err_m_mov2 +
                         err_s_fix3 + err_m_fix3 + err_s_mov3 + err_m_mov3 +
                         err_s_fix4 + err_m_fix4 + err_s_mov4 + err_m_mov4 +
                         err_s_fix5 + err_m_fix5 + err_s_mov5 + err_m_mov5) * weight[2]

            err = err_img + err_flow + err_domain + err_dice

            epoch_sim_loss.append(err_img.item())
            epoch_grad_loss.append(err_flow.item())
            epoch_domain_loss.append(err_domain.item())
            epoch_total_loss.append(err.item())

            optimizer.zero_grad()
            err.backward()
            optimizer.step()

        print("epoch: %d, time: %ds, total loss:%.4e, sim loss:%.4e, grad loss:%.4e, domain loss:%.4e" % (
            epoch + 1,
            time.time() - epoch_start_time,
            np.mean(epoch_total_loss),
            np.mean(epoch_sim_loss),
            np.mean(epoch_grad_loss),
            np.mean(epoch_domain_loss)
        ))

        dice_results = []
        net.eval()

        for i in range(len_val_dataloader):
            data_val = val_data_iter.__next__()
            fixed, moving, fixed_seg, moving_seg = data_val

            fixed = torch.unsqueeze(fixed, dim=0)
            moving = torch.unsqueeze(moving, dim=0)
            fixed_seg = torch.unsqueeze(fixed_seg, dim=0)
            moving_seg = torch.unsqueeze(moving_seg, dim=0)

            with torch.no_grad():
                flow_s, flow_m, warped_us_s, warped_us_m = net(fixed, moving, 'test', epoch, alpha)

            warped_seg = stn(moving_seg, flow_s, mode='nearest')[0, 0, :, :, :]
            dice_score_reg = dicegup(warped_seg, fixed_seg[0, 0, :, :, :])
            dice_score_reg = dice_score_reg.cpu().numpy()
            dice_results.append(dice_score_reg)

        val_dice = np.mean(dice_results)
        if val_dice > best_val:
            best_val = val_dice
            torch.save({
                'epoch': epoch,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict()
            }, model_path + 'DECAF_{%d}.pth' % (val_dice*10000))
            print('Saving model at epoch %d, BEST dice %.6f' % (epoch + 1, best_val))

