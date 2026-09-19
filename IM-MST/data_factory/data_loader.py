import torch
import os
import random
from torch.utils.data import Dataset, Subset
from torch.utils.data import DataLoader
import numpy as np
import collections
import numbers
import math
from sklearn.preprocessing import StandardScaler
import pickle
'''
'''

class SWaTSegLoader(Dataset):
    """
    用于加载 SWaT 数据集的分段数据加载器。
    期望 data_path 目录下有 'SWaT_train.npy'、'SWaT_test.npy' 和 'SWvaT_test_label.npy' 三个文件。
    如果不存在这些文件，会回退到 'train.npy'、'test.npy'、'test_label.npy' 或 'labels.npy'。
    """
    def __init__(self, data_path: str, patch_size: int, step: int, mode: str = 'train') -> None:
        self.mode = mode
        self.step = step
        self.patch_size = patch_size
        self.scaler = StandardScaler()

        train_path = os.path.join(data_path, 'SWaT_train.npy')
        test_path = os.path.join(data_path, 'SWaT_test.npy')
        label_path = os.path.join(data_path, 'SWaT_test_label.npy')

        if not os.path.exists(train_path) and os.path.exists(os.path.join(data_path, 'train.npy')):
            train_path = os.path.join(data_path, 'train.npy')
        if not os.path.exists(test_path) and os.path.exists(os.path.join(data_path, 'test.npy')):
            test_path = os.path.join(data_path, 'test.npy')
        if not os.path.exists(label_path):
            if os.path.exists(os.path.join(data_path, 'test_label.npy')):
                label_path = os.path.join(data_path, 'test_label.npy')
            elif os.path.exists(os.path.join(data_path, 'labels.npy')):
                label_path = os.path.join(data_path, 'labels.npy')

        data = np.load(train_path)
        data = np.nan_to_num(data)  # 替换 NaN 为 0 或其他数值
        self.scaler.fit(data)
        self.train = self.scaler.transform(data)

        test_data = np.load(test_path)
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)

        self.test_labels = np.load(label_path)

        print("test:", self.test.shape)
        print("train:", self.train.shape)
        print("test_label:",self.test_labels.shape)

    def __len__(self) -> int:
        """计算可用窗口的数量。"""
        if self.mode == 'train':
            return (self.train.shape[0] - self.patch_size) // self.step + 1
        elif self.mode == 'test':
            return (self.test.shape[0] - self.patch_size) // self.step + 1
        return (self.train.shape[0] - self.patch_size) // self.step + 1

    def __getitem__(self, index: int):
        """根据索引返回一个窗口的数据和对应的标签。"""
        start = index * self.step
        if self.mode == 'train':
            return (
                np.float32(self.train[start:start + self.patch_size]),
                np.float32(self.test_labels[0:self.patch_size])
            )
        elif self.mode == 'test':
            return (
                np.float32(self.test[start:start + self.patch_size]),
                np.float32(self.test_labels[start:start + self.patch_size])
            )
        return (
            np.float32(self.train[start:start + self.patch_size]),
            np.float32(self.test_labels[0:self.patch_size])
        )

class PSMSegLoader(Dataset):
    def __init__(self, data_path, patch_size, step, mode="train"):
        import pandas as pd

        self.mode = mode
        self.step = step
        self.patch_size = patch_size
        self.scaler = StandardScaler()

        data = pd.read_csv(data_path + '/train.csv')
        data = data.values[:, 1:]

        data = np.nan_to_num(data)

        self.scaler.fit(data)
        data = self.scaler.transform(data)

        test_data = pd.read_csv(data_path + '/test.csv')
        test_data = test_data.values[:, 1:]
        test_data = np.nan_to_num(test_data)

        self.test = self.scaler.transform(test_data)
        self.train = data

        self.test_labels = pd.read_csv(data_path + '/test_label.csv').values[:, 1:]

        print("test:", self.test.shape)
        print("train:", self.train.shape)
        print("test_label:",self.test_labels.shape)

    def __len__(self):
        """
        Number of images in the object dataset.
        mode : "train" or "test"
        """
        if self.mode == "train":
            return (self.train.shape[0] - self.patch_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.patch_size) // self.step + 1
        else:
            return (self.train.shape[0] - self.patch_size) // self.step + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.patch_size]), np.float32(self.test_labels[index:index + self.patch_size])
        else:
            return np.float32(self.train[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])

class MSLSegLoader(Dataset):
    def __init__(self, data_path, patch_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.patch_size = patch_size
        self.scaler = StandardScaler()

        data = np.load(data_path + "/MSL_train.npy")
        self.scaler.fit(data)
        data = self.scaler.transform(data)

        test_data = np.load(data_path + "/MSL_test.npy")
        self.test = self.scaler.transform(test_data)

        self.train = data

        self.test_labels = np.load(data_path + "/MSL_test_label.npy")
        print("test:", self.test.shape)
        print("train:", self.train.shape)
        print("test_label:",self.test_labels.shape)

    def __len__(self):

        if self.mode == "train":
            return (self.train.shape[0] - self.patch_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.patch_size) // self.step + 1
        else:
            return (self.train.shape[0] - self.patch_size) // self.step + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.patch_size]), np.float32(
                self.test_labels[index:index + self.patch_size])
        else:
            return np.float32(self.train[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])

class SMAPSegLoader(Dataset):
    def __init__(self, data_path, patch_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.patch_size = patch_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/SMAP_train.npy")
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/SMAP_test.npy")
        self.test = self.scaler.transform(test_data)

        self.train = data
        self.test_labels = np.load(data_path + "/SMAP_test_label.npy")
        print("test:", self.test.shape)
        print("train:", self.train.shape)
        print("test_label:",self.test_labels.shape)

    def __len__(self):

        if self.mode == "train":
            return (self.train.shape[0] - self.patch_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.patch_size) // self.step + 1
        else:
            return (self.train.shape[0] - self.patch_size) // self.step + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.patch_size]), np.float32(
                self.test_labels[index:index + self.patch_size])
        else:
            return np.float32(self.train[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])

class SMDSegLoader(Dataset):
    def __init__(self, data_path, patch_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.patch_size = patch_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/SMD_train.npy")
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/SMD_test.npy")
        self.test = self.scaler.transform(test_data)
        self.train = data
        data_len = len(self.train)
        self.test_labels = np.load(data_path + "/SMD_test_label.npy")
        print("test:", self.test.shape)
        print("train:", self.train.shape)
        print("test_label:",self.test_labels.shape)

    def __len__(self):

        if self.mode == "train":
            return (self.train.shape[0] - self.patch_size) // self.step + 1
        elif (self.mode == 'test'):
            return (self.test.shape[0] - self.patch_size) // self.step + 1
        else:
            return (self.train.shape[0] - self.patch_size) // self.step + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])
        elif (self.mode == 'test'):
            return np.float32(self.test[index:index + self.patch_size]), np.float32(
                self.test_labels[index:index + self.patch_size])
        else:
            return np.float32(self.train[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])

class WADISegLoader(Dataset):
    """
    用于加载 WADI 数据集的分段数据加载器。会优先使用 WADI_train.npy、
    WADI_test.npy 和 WADI_test_label.npy，如果不存在则退回到通用文件名。
    加载训练集并拟合 StandardScaler，然后对训练集和测试集应用同一标准化。
    """

    def __init__(self, data_path: str, patch_size: int, step: int, mode: str = 'train') -> None:
        self.mode = mode
        self.step = step
        self.patch_size = patch_size
        self.scaler = StandardScaler()

        train_path = os.path.join(data_path, 'WADI_train.npy')
        test_path = os.path.join(data_path, 'WADI_test.npy')
        label_path = os.path.join(data_path, 'WADI_test_label.npy')

        if not os.path.exists(train_path) and os.path.exists(os.path.join(data_path, 'train.npy')):
            train_path = os.path.join(data_path, 'train.npy')
        if not os.path.exists(test_path) and os.path.exists(os.path.join(data_path, 'test.npy')):
            test_path = os.path.join(data_path, 'test.npy')
        if not os.path.exists(label_path):
            if os.path.exists(os.path.join(data_path, 'test_label.npy')):
                label_path = os.path.join(data_path, 'test_label.npy')
            elif os.path.exists(os.path.join(data_path, 'labels.npy')):
                label_path = os.path.join(data_path, 'labels.npy')

        data = np.load(train_path)
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        self.train = self.scaler.transform(data)

        test_data = np.load(test_path)
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)

        labels = np.load(label_path)
        if labels.ndim == 1:
            labels = labels.reshape(-1, 1)
        self.test_labels = labels

        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self) -> int:
        """计算窗口数量"""
        if self.mode == 'train':
            return (self.train.shape[0] - self.patch_size) // self.step + 1
        elif self.mode == 'test':
            return (self.test.shape[0] - self.patch_size) // self.step + 1
        return (self.train.shape[0] - self.patch_size) // self.step + 1

    def __getitem__(self, index: int):
        """返回窗口数据及标签"""
        start = index * self.step
        if self.mode == 'train':
            return (
                np.float32(self.train[start:start + self.patch_size]),
                np.float32(self.test_labels[0:self.patch_size])
            )
        elif self.mode == 'test':
            return (
                np.float32(self.test[start:start + self.patch_size]),
                np.float32(self.test_labels[start:start + self.patch_size])
            )
        return (
            np.float32(self.train[start:start + self.patch_size]),
            np.float32(self.test_labels[0:self.patch_size])
        )

class NIPS_TS_GECCOSegLoader(object):
    def __init__(self, data_path, patch_size, step, mode="train", verbose=True):
        self.mode = mode
        self.step = step
        self.patch_size = patch_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/NIPS_TS_GECCO_train.npy")
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/NIPS_TS_GECCO_test.npy")
        self.test = self.scaler.transform(test_data)

        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/NIPS_TS_GECCO_test_label.npy")
        if verbose:
            print("test:", self.test.shape)
            print("train:", self.train.shape)
            print("test_label:", self.test_labels.shape)

    def __len__(self):

        if self.mode == "train":
            return (self.train.shape[0] - self.patch_size) // self.step + 1
        elif self.mode == 'val':
            return (self.val.shape[0] - self.patch_size) // self.step + 1
        elif self.mode == 'test':
            return (self.test.shape[0] - self.patch_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.patch_size) // self.patch_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.patch_size]), np.float32(np.zeros(self.patch_size))
        elif self.mode == 'val':
            return np.float32(self.val[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])
        elif self.mode == 'test':
            return np.float32(self.test[index:index + self.patch_size]), np.float32(
                self.test_labels[index:index + self.patch_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.patch_size:index // self.step * self.patch_size + self.patch_size]), np.float32(
                self.test_labels[index // self.step * self.patch_size:index // self.step * self.patch_size + self.patch_size])

class NIPS_TS_SwanSegLoader(object):
    def __init__(self, data_path, patch_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.patch_size = patch_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/NIPS_TS_Swan_train.npy")
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/NIPS_TS_Swan_test.npy")
        self.test = self.scaler.transform(test_data)

        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/NIPS_TS_Swan_test_label.npy")
        print("test:", self.test.shape)
        print("train:", self.train.shape)
        print("test_label:",self.test_labels.shape)

    def __len__(self):
        if self.mode == "train":
            return (self.train.shape[0] - self.patch_size) // self.step + 1
        elif self.mode == 'val':
            return (self.val.shape[0] - self.patch_size) // self.step + 1
        elif self.mode == 'test':
            return (self.test.shape[0] - self.patch_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.patch_size) // self.patch_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.patch_size]), np.float32(np.zeros(self.patch_size))
        elif self.mode == 'val':
            return np.float32(self.val[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])
        elif self.mode == 'test':
            return np.float32(self.test[index:index + self.patch_size]), np.float32(
                self.test_labels[index:index + self.patch_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.patch_size:index // self.step * self.patch_size + self.patch_size]), np.float32(
                self.test_labels[index // self.step * self.patch_size:index // self.step * self.patch_size + self.patch_size])

class NIPS_TS_CCardSegLoader(object):
    def __init__(self, data_path, patch_size, step, mode="train"):
        self.mode = mode
        self.step = step
        self.patch_size = patch_size
        self.scaler = StandardScaler()
        data = np.load(data_path + "/NIPS_TS_creditcard_train.npy")
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(data_path + "/NIPS_TS_creditcard_test.npy")
        self.test = self.scaler.transform(test_data)

        self.train = data
        self.val = self.test
        self.test_labels = np.load(data_path + "/NIPS_TS_creditcard_test_label.npy")
        print("test:", self.test.shape)
        print("train:", self.train.shape)
        print("test_label:",self.test_labels.shape)

    def __len__(self):

        if self.mode == "train":
            return (self.train.shape[0] - self.patch_size) // self.step + 1
        elif self.mode == 'val':
            return (self.val.shape[0] - self.patch_size) // self.step + 1
        elif self.mode == 'test':
            return (self.test.shape[0] - self.patch_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.patch_size) // self.patch_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.mode == "train":
            return np.float32(self.train[index:index + self.patch_size]), np.float32(np.zeros(self.patch_size))
        elif self.mode == 'val':
            return np.float32(self.val[index:index + self.patch_size]), np.float32(self.test_labels[0:self.patch_size])
        elif self.mode == 'test':
            return np.float32(self.test[index:index + self.patch_size]), np.float32(
                self.test_labels[index:index + self.patch_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.patch_size:index // self.step * self.patch_size + self.patch_size]), np.float32(
                self.test_labels[index // self.step * self.patch_size:index // self.step * self.patch_size + self.patch_size])

class PatchContextDataset(Dataset):
    def __init__(self, dataset, context_size):
        self.dataset = dataset
        self.context_size = int(context_size)
        if self.context_size < 3 or self.context_size % 2 == 0:
            raise ValueError("MTC context_size must be an odd integer >= 3")
        if len(self.dataset) < self.context_size:
            raise ValueError(
                f"MTC context_size={self.context_size} exceeds dataset windows={len(self.dataset)}"
            )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        target, label = self.dataset[index]
        half = self.context_size // 2
        start = max(0, min(index - half, len(self.dataset) - self.context_size))
        context_indices = range(start, start + self.context_size)
        context = np.stack([self.dataset[i][0] for i in context_indices], axis=0).astype(np.float32)
        return {
            "target": np.float32(target),
            "context": context,
            "target_position": np.int64(index - start),
        }, label

def get_loader_segment(data_path, batch_size, patch_size=100, step=100, mode='train', dataset='KDD', val_ratio=0.2,
                       mtc_context_size=0, verbose=True):
    '''
    mode : 'train' 或 'test'
    dataset : 数据集名称，如 'SMD', 'MSL', 'SMAP', 'PSM', 'SWaT' 等
    '''

    if (dataset == 'SMD'):
        dataset = SMDSegLoader(data_path, patch_size, step, mode)
    elif (dataset == 'MSL'):
        dataset = MSLSegLoader(data_path, patch_size, step, mode)
    elif (dataset == 'SMAP'):
        dataset = SMAPSegLoader(data_path, patch_size, step, mode)
    elif (dataset == 'PSM'):
        dataset = PSMSegLoader(data_path, patch_size, step, mode)
    elif (dataset == 'SWaT'):
        dataset = SWaTSegLoader(data_path, patch_size, step, mode)
    elif (dataset == 'WADI'):
        dataset = WADISegLoader(data_path, patch_size, step, mode)
    elif dataset == 'NIPS_TS_GECCO':
        dataset = NIPS_TS_GECCOSegLoader(data_path, patch_size, step, mode, verbose=verbose)
    elif dataset == 'NIPS_TS_Swan':
        dataset = NIPS_TS_SwanSegLoader(data_path, patch_size, step, mode)
    elif dataset == 'NIPS_TS_Creditcard':
        dataset = NIPS_TS_CCardSegLoader(data_path, patch_size, step, mode)

    if int(mtc_context_size) > 0:
        dataset = PatchContextDataset(dataset, context_size=mtc_context_size)

    shuffle = False
    if mode == 'train':
        shuffle = True

        dataset_len = int(len(dataset))
        train_use_len = int(dataset_len * (1 - val_ratio))
        val_use_len = int(dataset_len * val_ratio)
        val_start_index = random.randrange(train_use_len)

        indices = torch.arange(dataset_len)

        train_sub_indices = torch.cat([indices[:val_start_index], indices[val_start_index+val_use_len:]])
        train_subset = Subset(dataset, train_sub_indices)

        val_sub_indices = indices[val_start_index:val_start_index+val_use_len]
        val_subset = Subset(dataset, val_sub_indices)

        train_loader = DataLoader(dataset=train_subset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
        val_loader = DataLoader(dataset=val_subset, batch_size=batch_size, shuffle=shuffle, num_workers=0)

        k_use_len = int(train_use_len*0.1)
        k_sub_indices = indices[:k_use_len]
        k_subset = Subset(dataset, k_sub_indices)
        k_loader = DataLoader(dataset=k_subset, batch_size=batch_size, shuffle=shuffle, num_workers=0)

        return train_loader, val_loader, k_loader

    data_loader = DataLoader(dataset=dataset,
                             batch_size=batch_size,
                             shuffle=shuffle,
                             num_workers=0)

    return data_loader, data_loader
