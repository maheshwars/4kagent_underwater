# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from BasicSR (https://github.com/xinntao/BasicSR)
# Copyright 2018-2020 BasicSR Authors
# ------------------------------------------------------------------------
import torch

# --- FINAL REGISTRY FIX ---
try:
    print("Attempting to force-register NAFNetLocal...")
    from basicsr.utils.registry import ARCH_REGISTRY
    import sys
    
    # Path where NAFNet_arch.py lives
    arch_path = "/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/basicsr/models/archs"
    if arch_path not in sys.path:
        sys.path.append(arch_path)
        
    # Import the class
    from NAFNet_arch import NAFNetLocal
    
    # Force it into the registry under the exact name the config wants
    ARCH_REGISTRY._obj_map['NAFNetLocal'] = NAFNetLocal
    print("✅ SUCCESS: NAFNetLocal is now manually registered!")
    
except Exception as e:
    print(f"❌ Registry Fix Failed: {e}")
# --------------------------

# --- INJECTION START: Manually load NAFNet Architecture ---
import importlib.util
import sys
sys.path.append('/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/basicsr/models/archs')
try:
    spec = importlib.util.spec_from_file_location("NAFNet_arch", r"/home/gpuuser6/maheshwar/4KAgent/executor/motion_deblurring/tools/NAFNet/basicsr/models/archs/NAFNet_arch.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["NAFNet_arch"] = module
    spec.loader.exec_module(module)
    print("Successfully loaded NAFNet_arch locally.")
except Exception as e:
    print(f"Failed to load NAFNet_arch: {e}")
# --- INJECTION END ---
import argparse
from os import path as osp
import yaml
import random
import logging

from basicsr.data import build_dataloader as create_dataloader, build_dataset as create_dataset
from basicsr.models import build_model as create_model
import basicsr.models.sr_model
from basicsr.utils import FileClient, imfrombytes, img2tensor, tensor2img, imwrite, get_env_info, get_root_logger, get_time_str, make_exp_dirs
from basicsr.utils.options import dict2str, ordered_yaml


import torch.nn.functional as F

def padding(img_lq, window_size=32):
    _, _, h, w = img_lq.size()
    mod_pad_h = (window_size - h % window_size) % window_size
    mod_pad_w = (window_size - w % window_size) % window_size
    img_lq = F.pad(img_lq, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
    return img_lq
from basicsr.utils import set_random_seed
from basicsr.utils.dist_util import get_dist_info, init_dist, master_only


def custom_parse_options(root_path, is_train=True):
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', type=str, required=True, help='Path to option YAML file.')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none', help='job launcher')
    parser.add_argument('--auto_resume', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument(
        '--force_yml', nargs='+', default=None, help='Force to update yml files. Examples: train:ema_decay=0.999')
    args = parser.parse_args()

    # parse yml to dict
    with open(args.opt, mode='r') as f:
        opt = yaml.load(f, Loader=ordered_yaml()[0])

    # distributed settings
    if args.launcher == 'none':
        opt['dist'] = False
        print('Disable distributed.', flush=True)
    else:
        opt['dist'] = True
        if args.launcher == 'slurm' and 'dist_params' in opt:
            init_dist(args.launcher, **opt['dist_params'])
        else:
            init_dist(args.launcher)
    opt['rank'], opt['world_size'] = get_dist_info()

    # random seed
    seed = opt.get('manual_seed')
    if seed is None:
        seed = random.randint(1, 10000)
        opt['manual_seed'] = seed
    set_random_seed(seed + opt['rank'])

    # force to update yml options
    # if args.force_yml is not None:
    #     for entry in args.force_yml:
    #         # now do not support creating new keys
    #         keys, value = entry.split('=')
    #         keys, value = keys.strip(), value.strip()
    #         value = _postprocess_yml_value(value)
    #         eval_str = 'opt'
    #         for key in keys.split(':'):
    #             eval_str += f'["{key}"]'
    #         eval_str += '=value'
    #         # using exec function
    #         exec(eval_str)

    opt['auto_resume'] = args.auto_resume
    opt['is_train'] = is_train

    # debug setting
    if args.debug and not opt['name'].startswith('debug'):
        opt['name'] = 'debug_' + opt['name']

    if opt['num_gpu'] == 'auto':
        opt['num_gpu'] = torch.cuda.device_count()

    # datasets
    for phase, dataset in opt['datasets'].items():
        # for multiple datasets, e.g., val_1, val_2; test_1, test_2
        phase = phase.split('_')[0]
        dataset['phase'] = phase
        if 'scale' in opt:
            dataset['scale'] = opt['scale']
        if dataset.get('dataroot_gt') is not None:
            dataset['dataroot_gt'] = osp.expanduser(dataset['dataroot_gt'])
        if dataset.get('dataroot_lq') is not None:
            dataset['dataroot_lq'] = osp.expanduser(dataset['dataroot_lq'])

    # paths
    for key, val in opt['path'].items():
        if (val is not None) and ('resume_state' in key or 'pretrain_network' in key):
            opt['path'][key] = osp.expanduser(val)

    if is_train:
        experiments_root = osp.join(root_path, 'experiments', opt['name'])
        opt['path']['experiments_root'] = experiments_root
        opt['path']['models'] = osp.join(experiments_root, 'models')
        opt['path']['training_states'] = osp.join(experiments_root, 'training_states')
        opt['path']['log'] = experiments_root
        opt['path']['visualization'] = osp.join(experiments_root, 'visualization')

        # change some options for debug mode
        if 'debug' in opt['name']:
            if 'val' in opt:
                opt['val']['val_freq'] = 8
            opt['logger']['print_freq'] = 1
            opt['logger']['save_checkpoint_freq'] = 8
    else:  # test
        ################### All for this!!!!!!!!!!!!!!! ###################
        # results_root = osp.join(root_path, 'results', opt['name'])
        results_root = osp.join(opt['path']['results'], opt['name'])
        ################### All for this!!!!!!!!!!!!!!! ###################
        opt['path']['results_root'] = results_root
        opt['path']['log'] = results_root
        opt['path']['visualization'] = osp.join(results_root, 'visualization')

    return opt, args

def custom_test_pipeline(root_path):
    # parse options, set distributed setting, set ramdom seed
    # opt, _ = parse_options(root_path, is_train=False)
    opt, _ = custom_parse_options(root_path, is_train=False)

    torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    # mkdir and initialize loggers
    make_exp_dirs(opt)
    log_file = osp.join(opt['path']['log'], f"test_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(logger_name='basicsr', log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(opt))

    # create test dataset and dataloader
    test_loaders = []
    for _, dataset_opt in sorted(opt['datasets'].items()):
        test_set = create_dataset(dataset_opt)
        test_loader = create_dataloader(
            test_set, dataset_opt, num_gpu=opt['num_gpu'], dist=opt['dist'], sampler=None, seed=opt['manual_seed'])
        logger.info(f"Number of test images in {dataset_opt['name']}: {len(test_set)}")
        test_loaders.append(test_loader)

    # create model
    # model: SRModel = build_model(opt)
    opt['model_type'] = 'ImageRestorationModel_basicsr'  # Hotfix for BasicSR 1.4.2
    opt['model_type'] = 'SRModel'  # Force use of SRModel because ImageRestorationModel is missing
    model = create_model(opt)

    for test_loader in test_loaders:
        test_set_name = test_loader.dataset.opt['name']
        logger.info(f'Testing {test_set_name}...')
        model.validation(test_loader, current_iter=opt['name'], tb_logger=None, save_img=opt['val']['save_img'])

if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    # test_pipeline(root_path)
    custom_test_pipeline(root_path)