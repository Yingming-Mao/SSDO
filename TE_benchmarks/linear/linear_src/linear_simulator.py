import numpy as np
from tqdm import tqdm
from .utils import linear_get_dir, linear_get_hists_from_folder

class LinearSimulator(object):
    def __init__(self, props):
        self.props = props
        self.get_train_test_file(props)

    def get_train_test_file(self, props):
        data_train_folder = linear_get_dir(props, is_test = False)
        data_test_folder = linear_get_dir(props, is_test = True)

        train_hist_files = linear_get_hists_from_folder(data_train_folder)
        test_hist_files = linear_get_hists_from_folder(data_test_folder)

        self.train_hist = Histories(train_hist_files, 'train')
        self.test_hist = Histories(test_hist_files, 'test')

    def set_mode(self, mode):
        hist_str = 'self.' + mode + '_hist'
        self.cur_hist = eval(hist_str)

import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

class Histories(object):

    def __init__(self, tm_files=None, htype=None):
        self.tms = []
        self.opts = []
        self.htype = htype

        # 并行加载文件
        with ThreadPoolExecutor() as executor:
            for fname in tm_files:
                print(f'[+] Populating Tms for file: {fname}')
                executor.submit(self.populate_tms, fname)
                executor.submit(self.read_opts, fname)

    def read_opts(self, fname):
        """
        读取 opt 文件并更新 self.opts
        """
        opt_file = fname.replace('hist', 'opt')
        try:
            # 使用 numpy 直接加载并转换类型
            data = np.loadtxt(opt_file, dtype=np.float64)
            self.opts.extend(data)
        except Exception as e:
            print(f"[-] Failed to read opts for {opt_file}: {e}")
            return None

    def populate_tms(self, fname):
        """
        读取 hist 文件并解析 tms
        """
        try:
            # 使用 numpy 加载整个文件
            data = np.loadtxt(fname, dtype=np.float64)
            # 每行是一个流量矩阵，将其展平
            tms = [line.flatten() for line in data]
            self.tms.extend(tms)
        except Exception as e:
            print(f"[-] Failed to populate Tms for {fname}: {e}")

    def parse_tm_line(self, line):
        """
        将单行解析为流量矩阵
        """
        # 使用 numpy 矢量化操作直接解析
        return np.array([float(x) for x in line.split() if x]).flatten()
