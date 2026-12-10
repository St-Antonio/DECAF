import nibabel as nib
import torch
import torch.utils.data as data
import numpy as np

class GetLoader_Brats2018(data.Dataset):
    def __init__(self, data_list, vol_size):
        fd = open(data_list, 'r')
        data_list = fd.read().splitlines()
        fd.close()
        self.n_data = len(data_list) // 4
        self.data_list = data_list
        self.vol_size = vol_size

    def __getitem__(self, item):
        fixed_seg = nib.load(self.data_list[item * 4])
        moving_seg = nib.load(self.data_list[item * 4 + 1])
        fixed = nib.load(self.data_list[item * 4 + 2])
        moving = nib.load(self.data_list[item * 4 + 3])

        fixed = np.array(fixed.dataobj)
        moving = np.array(moving.dataobj)
        fixed_seg = np.array(fixed_seg.dataobj)
        moving_seg = np.array(moving_seg.dataobj)

        fixed = center_crop(fixed, self.vol_size)
        moving = center_crop(moving, self.vol_size)
        fixed_seg = center_crop(fixed_seg, self.vol_size)
        moving_seg = center_crop(moving_seg, self.vol_size)

        if np.mean(fixed) > 1:
            fixed = imgnorm(fixed)
            moving = imgnorm(moving)

        fixed = torch.tensor(fixed, dtype=torch.float32, device='cuda')
        moving = torch.tensor(moving, dtype=torch.float32, device='cuda')
        fixed_seg = torch.from_numpy(fixed_seg).float().cuda()
        moving_seg = torch.from_numpy(moving_seg).float().cuda()

        return fixed, moving, fixed_seg, moving_seg

    def __len__(self):
        return self.n_data


class GetLoader_SRreg(data.Dataset):
    def __init__(self, data_list, vol_size):
        fd = open(data_list, 'r')
        data_list = fd.read().splitlines()
        fd.close()
        self.n_data = len(data_list) // 4
        self.data_list = data_list
        self.vol_size = vol_size

    def __getitem__(self, item):
        moving = nib.load(self.data_list[item * 4])
        fixed = nib.load(self.data_list[item * 4 + 1])
        moving_seg = nib.load(self.data_list[item * 4 + 2])
        fixed_seg = nib.load(self.data_list[item * 4 + 3])


        fixed = np.array(fixed.dataobj)
        moving = np.array(moving.dataobj)
        fixed_seg = np.array(fixed_seg.dataobj)
        moving_seg = np.array(moving_seg.dataobj)

        target_size = self.vol_size
        fixed = center_crop(fixed, target_size)
        moving = center_crop(moving, target_size)
        fixed_seg = center_crop(fixed_seg, target_size)
        moving_seg = center_crop(moving_seg, target_size)

        if np.mean(fixed) > 1:
            fixed = imgnorm(fixed)
            moving = imgnorm(moving)

        fixed = torch.tensor(fixed, dtype=torch.float32, device='cuda')
        moving = torch.tensor(moving, dtype=torch.float32, device='cuda')
        fixed_seg = torch.from_numpy(fixed_seg).float().cuda()
        moving_seg = torch.from_numpy(moving_seg).float().cuda()


        return fixed, moving, fixed_seg, moving_seg

    def __len__(self):
        return self.n_data


def get_nii_info(fixed_path):
    fixed = nib.load(fixed_path)
    nii_header = fixed.header
    nii_affine = fixed.affine
    return nii_header, nii_affine


def tensor_to_nii(tensor, output_path):
    if len(tensor.shape) == 3:
        tensor = tensor
    else:
        tensor = tensor.squeeze()

    nii_header, nii_affine = get_nii_info(r'D:\Datasets\BraTS2018\MICCAI_BraTS_2018_Data_Training_LC\HGG\Brats18_2013_10_1\Brats18_2013_10_1_t1.nii')

    numpy_array = tensor.cpu().detach().numpy()
    nifti_image = nib.Nifti1Image(numpy_array, affine=nii_affine, header=nii_header)
    nib.save(nifti_image, output_path)


def fea2nii(feature, path, name):
    ch = feature.shape[1]
    print(ch)

    for i in range(ch):
        feature_i = feature[:, i, :, :, :]
        tensor_to_nii(feature_i, path + '/%s_%d.nii.gz' % (name, i))
    print('已保存')


def center_crop(data, target_size):
    depth, height, width = data.shape
    target_depth, target_height, target_width = target_size

    start_d = (depth - target_depth) // 2
    start_h = (height - target_height) // 2
    start_w = (width - target_width) // 2

    return data[
           start_d:start_d + target_depth,
           start_h:start_h + target_height,
           start_w:start_w + target_width
           ]


def load_4D_with_crop2(X, cropx, cropy, cropz):

    x, y, z = X.shape
    startx = x // 2 - cropx // 2
    starty = y // 2 - cropy // 2
    startz = z // 2 - cropz // 2

    X = X[startx:startx + cropx, starty:starty + cropy, startz:startz + cropz]

    X = np.reshape(X, X.shape)
    return X


def imgnorm(img):
    max_v = np.max(img)
    min_v = np.min(img)
    norm_img = (img - min_v) / (max_v - min_v)
    return norm_img
