
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join('..','..'))
# Project root directory
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))


sys.path.append(project_root)
from torch import nn
import torch
import numpy as np
from torch.utils.data import DataLoader
import random

from dote_helper import parse_args
from src.dl_model import DeepModel, DeepModelDataset
from src.dl_net import DeepNetWork
from src.dote_env import DoteEnv
from src.dote_net import DoteNetWork
from src.dote_model import Dote, DoteDataset
from src.config import MODEL_DIR
from collections import defaultdict


from linear_src.linear_env import LinearEnv
from linear_src.utils import Get_edge_to_path

def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


set_seed(521000)


def benchmark(props):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    env = DoteEnv(props)
    deep_model = DeepModel(props, env, device)


    import random

    # Fix seed to ensure the same edges are selected each run
    random.seed(42)

    if props.mode == 'train':
        train_dataset = DeepModelDataset(props, env, 'train')
        train_dl = DataLoader(train_dataset, batch_size=props.batch_size, shuffle=True)
        model = DeepNetWork( env.num_nodes * (env.num_nodes - 1), env.num_paths,
                              props.num_layer).double()
        optimizer = torch.optim.Adam(model.parameters())
        deep_model.train(train_dl, model, optimizer, device)
    elif props.mode == 'test':
        test_dataset = DeepModelDataset(props, env, 'test')
        test_dl = DataLoader(test_dataset, batch_size=1, shuffle=False)
        model = torch.load(f'{MODEL_DIR}/{props.topo_name}_{props.opt_name}.pt', weights_only=False) if props.opt_name \
            else torch.load(f'{MODEL_DIR}/{props.topo_name}.pt', weights_only=False)
        deep_model.test(test_dl, model, device,paths)

    return


if __name__ == '__main__':
    props = parse_args(sys.argv[1:])
    benchmark(props)
