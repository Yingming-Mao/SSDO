import argparse

def add_default_args(parser):

    parser.add_argument('--topo_name', type=str, default = 'Facebook_pod_a')
    parser.add_argument('--paths_file', type=str, default = 'tunnels.txt')
    parser.add_argument('--path_num', type=int, default=3)
    parser.add_argument('--time_limit', type=int, default = 10)
    
    parser.add_argument('--hist_len', type=int, default = 1)

    parser.add_argument('--TE_solver', type=str, default = 'LPTOP')
    parser.add_argument('--type', type=str, default = 'sparse')
    parser.add_argument('--failure_num', type=str, default = '0')
    # LPTOP
    parser.add_argument('--p', type=float, default = 20)
    # POP
    parser.add_argument('--pop_num', type=float, default = 5)
    # Jupiter
    parser.add_argument('--spread', type=float, default = 0.5)

    # COPE
    parser.add_argument('--beta', type=float, default = 1.5)
    parser.add_argument('--budget', action='store_true', default=False)
    # parser.add_argument('--mode', type=str, default = 'test')
    parser.add_argument('--mode', type=str, default = 'test')
    parser.add_argument('--batch_size', type=int, default = 30)
    parser.add_argument('--epochs', type=int, default = 1)
    parser.add_argument('--num_layer', type=int, default = 3)

    # parser.add_argument('--hist_len', type=int, default = 12)
    parser.add_argument('--alpha', type=float, default = 0.03)

    parser.add_argument('--opt_name', type=str, default = '')
    return parser

def parse_args(args):
    parser = argparse.ArgumentParser()
    parser = add_default_args(parser)
    
    return parser.parse_args(args)