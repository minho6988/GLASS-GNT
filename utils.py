import numpy as np

import csv
import os
import cv2
import random
import torch
import shutil

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def distribution_judge(img, name):
    """Judge the distribution of specific category.

    Args:
        img: [np.array] Image of the category to be judged.
        name: [str] Name of the category.
    """
    img_ = cv2.resize(img, (289, 289))
    img = cv2.cvtColor(img_, cv2.COLOR_BGR2GRAY)
    img = cv2.blur(img, (39, 39))

    dft = cv2.dft(np.float32(img), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    magnitude = 20 * np.log(cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1]))
    magnitude[magnitude > 170] = 255
    magnitude[magnitude <= 170] = 0

    height, width = magnitude.shape
    center = (height // 2, width // 2)
    y_indices, x_indices = np.where(magnitude == 255)
    y_all, x_all = np.indices((2 * height, 2 * width))

    l1_dist_x = np.abs(x_indices - center[1])
    l1_dist_y = np.abs(y_indices - center[0])

    dist = np.sqrt((x_indices - center[1]) ** 2 + (y_indices - center[0]) ** 2)
    l2_dist_all = np.sqrt((x_all - center[1]) ** 2 + (y_all - center[0]) ** 2)

    side_x = np.max(l1_dist_x)
    side_y = np.max(l1_dist_y)
    radius = np.max(dist)
    points_num = len(dist)

    l1_density = points_num / (4 * np.max([side_x, 1]) * np.max([side_y, 1]))
    l2_density = points_num / (np.sum(l2_dist_all <= radius) + 1e-10)
    flag = 1 if (l1_density > 0.21 or l2_density > 0.21) and radius > 12 and points_num > 60 else 0
    type = 'Maniflod' if flag == 0 else 'HyperSphere'
    print(f'Distribution: {flag} / {type}.')

    output_path = './results/judge/fft/' + str(flag) + '/' + name + '.png'
    img_up = np.hstack([img_, np.repeat(magnitude, 3).reshape((height, width, 3))])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, img_up)
    return flag


def create_storage_folder(
        main_folder_path, project_folder, group_folder, run_name, mode="iterate"
):
    os.makedirs(main_folder_path, exist_ok=True)
    save_path = main_folder_path
    return save_path


def set_torch_device(gpu_ids):
    """Returns correct torch.device.

    Args:
        gpu_ids: [list] list of gpu ids. If empty, cpu is used.
    """
    if len(gpu_ids):
        return torch.device("cuda:{}".format(gpu_ids[0]))
    return torch.device("cpu")


def fix_seeds(seed, with_torch=True, with_cuda=True):
    """Fixed available seeds for reproducibility.

    Args:
        seed: [int] Seed value.
        with_torch: Flag. If true, torch-related seeds are fixed.
        with_cuda: Flag. If true, torch+cuda-related seeds are fixed
    """
    random.seed(seed)
    np.random.seed(seed)
    if with_torch:
        torch.manual_seed(seed)
    if with_cuda:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def compute_and_store_final_results(
        results_path,
        results,
        column_names,
        row_names=None,
):
    """Store computed results as CSV file.

    Args:
        results_path: [str] Where to store result csv.
        results: [List[List]] List of lists containing results per dataset,
                 with results[i][0] == 'dataset_name' and results[i][1:6] =
                 [instance_auroc, full_pixelwisew_auroc, full_pro,
                 anomaly-only_pw_auroc, anomaly-only_pro]
    """
    if row_names is not None:
        assert len(row_names) == len(results), "#Rownames != #Result-rows."

    mean_metrics = {}
    for i, result_key in enumerate(column_names):
        mean_metrics[result_key] = np.mean([x[i] for x in results])

    savename = os.path.join(results_path, "results.csv")
    with open(savename, "w") as csv_file:
        csv_writer = csv.writer(csv_file, delimiter=",")
        header = column_names
        if row_names is not None:
            header = ["Row Names"] + header

        csv_writer.writerow(header)
        for i, result_list in enumerate(results):
            csv_row = result_list
            if row_names is not None:
                csv_row = [row_names[i]] + result_list
            csv_writer.writerow(csv_row)
        mean_scores = list(mean_metrics.values())
        if row_names is not None:
            mean_scores = ["Mean"] + mean_scores
        csv_writer.writerow(mean_scores)

    mean_metrics = {"mean_{0}".format(key): item for key, item in mean_metrics.items()}
    return mean_metrics


def del_remake_dir(path, del_flag=True):
    if os.path.exists(path):
        if del_flag:
            shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path, exist_ok=True)
    else:
        os.makedirs(path, exist_ok=True)


def torch_format_2_numpy_img(img):
    if img.shape[0] == 3:
        img = img.transpose([1, 2, 0])
        img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
        img = img[:, :, [2, 1, 0]]
        img = (img * 255).astype('uint8')
    else:
        img = img.transpose([1, 2, 0])
        img = np.repeat(img, 3, axis=-1)
        img = (img * 255).astype('uint8')
    return img


def create_gabor_kernel(theta, ksize, sigma=4.0, lambd=5, gamma=0.5, psi=0):
    y, x = np.meshgrid(np.linspace(-1, 1, ksize), np.linspace(-1, 1, ksize))
    rot_x = x * np.cos(theta) + y * np.sin(theta)
    rot_y = -x * np.sin(theta) + y * np.cos(theta)
    g = np.exp(-0.5 * (rot_x ** 2 + gamma ** 2 * rot_y ** 2) / sigma ** 2)
    g *= np.cos(2 * np.pi * rot_x / lambd + psi)

    return torch.tensor(g, dtype=torch.float32)


def generate_gabor_noise(mean, std, shape):
    # rows, cols = shape

    gabor_noise = torch.zeros(shape, dtype=torch.float32)
    ksize = 9

    for i in range(gabor_noise.shape[1]):
        slice_gabor_noise = gabor_noise[i]

        size = int(np.sqrt(len(slice_gabor_noise)))
        slice_gabor_noise = slice_gabor_noise.reshape(size, size)

        rows, cols = slice_gabor_noise.shape

        theta = np.linspace(0, np.pi, 8)

        select_theta = random.choice(theta)

        gabor_kernel = create_gabor_kernel(select_theta, ksize)
        gabor_kernel = gabor_kernel.unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions

        noise_channel = torch.randn((1, 1, rows, cols), dtype=torch.float32)
        filtered_noise = torch.nn.functional.conv2d(noise_channel, gabor_kernel, padding=ksize // 2)

        gabor_noise[i] = filtered_noise.flatten()

    # Calculate mean
    noise_mean = torch.mean(gabor_noise)

    # Calculate standard deviation
    noise_std = torch.std(gabor_noise)

    # Normalize the tensor to mean zero and standard deviation of 1
    normalize_gabor_noise = (gabor_noise - noise_mean) / noise_std

    scaled_gabor_noise = (normalize_gabor_noise * std) + mean

    # for i in range(scaled_gabor_noise.shape[1]):
    #     slice_gabor_noise = scaled_gabor_noise[i]
    #
    #     size = int(np.sqrt(len(slice_gabor_noise)))
    #     slice_gabor_noise = slice_gabor_noise.reshape(size, size)
    #
    #     slice_gabor_noise = slice_gabor_noise.unsqueeze(0).detach().cpu().numpy()
    #     slice_gabor_noise_numpy = utils.torch_format_2_numpy_img(slice_gabor_noise)
    #
    #     file_name = str(i) + ".png"
    #
    #     cv2.imwrite("z_example\\" + file_name, slice_gabor_noise_numpy)

    return scaled_gabor_noise.float()


def draw_image(img, aug, gab_1, gab_2, mas, device, name, cur_epoch, i_iter):

    os.makedirs("z_gauss_synthesis", exist_ok=True)
    os.makedirs("z_gabor_synthesis", exist_ok=True)

    # check augmentation image
    for a in range(len(aug)):
        img_img = torch_format_2_numpy_img(img[a].detach().cpu().numpy())
        aug_img = torch_format_2_numpy_img(aug[a].detach().cpu().numpy())
        gab_img_1 = torch_format_2_numpy_img(gab_1[a].detach().cpu().numpy())
        gab_img_2 = torch_format_2_numpy_img(gab_2[a].detach().cpu().numpy())

        temp = mas[a].detach().cpu().numpy()
        temp = np.expand_dims(temp, axis=0)
        mas_img = torch_format_2_numpy_img(temp)
        mas_img = cv2.resize(mas_img, (288, 288))

        img_set = np.hstack([img_img, mas_img, aug_img])
        img_set = cv2.resize(img_set, (256 * 3, 256))

        img_set2 = np.hstack([img_img, mas_img, gab_img_1])
        img_set2 = cv2.resize(img_set2, (256 * 3, 256))

        img_set3 = np.hstack([img_img, mas_img, gab_img_2])
        img_set3 = cv2.resize(img_set3, (256 * 3, 256))

        file_name_1 = name + "_" + str(cur_epoch) + "_" + str(i_iter) + "_" + str(a) + ".png"
        file_name_2 = name + "_" + str(cur_epoch) + "_" + str(i_iter) + "_" + str(a) + ".png"
        file_name_3 = name + "_" + str(cur_epoch) + "_" + str(i_iter) + "_" + str(a) + "_2.png"

        cv2.imwrite("z_gauss_synthesis\\" + file_name_1, img_set)
        cv2.imwrite("z_gabor_synthesis\\" + file_name_2, img_set2)
        cv2.imwrite("z_gabor_synthesis\\" + file_name_3, img_set3)


def draw_noise(gaus, gabo, name, cur_epoch, i_iter):

    os.makedirs("z_gauss_noise", exist_ok=True)
    os.makedirs("z_gabor_noise", exist_ok=True)

    for a in range(gaus.shape[1]):
        slice_gaus = gaus[a].detach().cpu().numpy()
        slice_gabo = gabo[a].detach().cpu().numpy()

        size = int(np.sqrt(len(slice_gaus)))

        slice_gaus = slice_gaus.reshape(size, size)
        slice_gabo = slice_gabo.reshape(size, size)

        slice_gaus = np.expand_dims(slice_gaus, axis=0)
        slice_gabo = np.expand_dims(slice_gabo, axis=0)

        slice_gaus = torch_format_2_numpy_img(slice_gaus)
        slice_gabo = torch_format_2_numpy_img(slice_gabo)

        file_name = name + "_" + str(cur_epoch) + "_" + str(i_iter) + ".png"

        cv2.imwrite("z_gauss_noise\\" + file_name, slice_gaus)
        cv2.imwrite("z_gabor_noise\\" + file_name, slice_gabo)


def draw_feature(true, gaus, gabo, name, cur_epoch, i_iter):

    os.makedirs("z_true_feature", exist_ok=True)
    os.makedirs("z_gauss_feature", exist_ok=True)
    os.makedirs("z_gabor_feature", exist_ok=True)

    for a in range(true.shape[1]):
        slice_true = true[a].detach().cpu().numpy()
        slice_gaus = gaus[a].detach().cpu().numpy()
        slice_gabo = gabo[a].detach().cpu().numpy()

        size = int(np.sqrt(len(slice_true)))

        slice_true = slice_true.reshape(size, size)
        slice_gaus = slice_gaus.reshape(size, size)
        slice_gabo = slice_gabo.reshape(size, size)

        slice_true = np.expand_dims(slice_true, axis=0)
        slice_gaus = np.expand_dims(slice_gaus, axis=0)
        slice_gabo = np.expand_dims(slice_gabo, axis=0)

        slice_true = torch_format_2_numpy_img(slice_true)
        slice_gaus = torch_format_2_numpy_img(slice_gaus)
        slice_gabo = torch_format_2_numpy_img(slice_gabo)

        file_name = name + "_" + str(cur_epoch) + "_" + str(i_iter) + ".png"

        cv2.imwrite("z_true_feature\\" + file_name, slice_true)
        cv2.imwrite("z_gauss_feature\\" + file_name, slice_gaus)
        cv2.imwrite("z_gabor_feature\\" + file_name, slice_gabo)