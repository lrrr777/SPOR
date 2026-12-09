import sys
import argparse
import os
import time
import logging
from datetime import datetime
from pathlib import Path

# PyTorch 2.6 changed torch.load's default to weights_only=True. Lightning
# checkpoints created by this project also contain trusted OmegaConf objects,
# so they require the legacy full-checkpoint loader for resume/evaluation.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

PROJECT_PARENT = Path(__file__).resolve().parents[1]
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='path to config file')
    parser.add_argument('--gpu', default='0', help='GPU(s) to be used')
    parser.add_argument('--resume', default=None, help='path to the weights to be resumed')
    parser.add_argument(
        '--resume_weights_only',
        action='store_true',
        help='specify this argument to restore only the weights (w/o training states), e.g. --resume path/to/resume --resume_weights_only'
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train', action='store_true')
    group.add_argument('--validate', action='store_true')
    group.add_argument('--test', action='store_true')
    group.add_argument('--predict', action='store_true')
    # group.add_argument('--export', action='store_true') # TODO: a separate export action

    parser.add_argument('--exp_dir', default='./exp')
    parser.add_argument('--runs_dir', default='./runs')
    parser.add_argument('--verbose', action='store_true', help='if true, set logging level to DEBUG')
    parser.add_argument('--no_loggers', action='store_true', help='disable TensorBoard/CSV loggers for debugging hangs')

    args, extras = parser.parse_known_args()
    extras = [arg[2:] if arg.startswith("--") else arg for arg in extras]

    # set CUDA_VISIBLE_DEVICES then import pytorch-lightning
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    n_gpus = len(args.gpu.split(','))
    
    import transientangelo_min.datasets as datasets
    import transientangelo_min.systems as systems
    import pytorch_lightning as pl
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
    from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
    from transientangelo_min.utils.callbacks import CodeSnapshotCallback, ConfigSnapshotCallback, CustomProgressBar
    from transientangelo_min.utils.misc import load_config
    import torch 

    torch.set_float32_matmul_precision("medium")
    
    # parse YAML config to OmegaConf
    config = load_config(args.config, cli_args=extras)
    config.cmd_args = vars(args)

    #you can adjust stuff here to get the exp names that u want
    config.trial_name = config.get('trial_name') or (config.tag + datetime.now().strftime('@%Y%m%d-%H%M%S'))
    config.exp_dir = config.get('exp_dir') or os.path.join(args.exp_dir, config.name)
    config.save_dir = config.get('save_dir') or os.path.join(config.exp_dir, config.trial_name, 'save')
    config.ckpt_dir = config.get('ckpt_dir') or os.path.join(config.exp_dir, config.trial_name, 'ckpt')
    config.code_dir = config.get('code_dir') or os.path.join(config.exp_dir, config.trial_name, 'code')
    config.config_dir = config.get('config_dir') or os.path.join(config.exp_dir, config.trial_name, 'config')
    
    
    
    logger = logging.getLogger('pytorch_lightning')
    if args.verbose:
        logger.setLevel(logging.DEBUG)

    if 'seed' not in config:
        config.seed = int(time.time() * 1000) % 1000
    pl.seed_everything(config.seed)

    
    print(f"Experiment: {config.tag} 🧪")
    
    if "baseline" in config.name:
        print(f"Reproducing baseline: {config.name.split('-')[0]} 👮")        
        
    for val in config["system"]["loss"]:
        if config["system"]["loss"][val] > 0:
            print(f"Using {val}, with weight {config['system']['loss'][val]}")
            
            

    dm = datasets.make(config.dataset.name, config.dataset)
    system = systems.make(config.system.name, config, load_from_checkpoint=None if not args.resume_weights_only else args.resume)

    callbacks = []
    if args.train:
        enable_progress_bar = bool(config.trainer.get("enable_progress_bar", True))
        progress_refresh_rate = int(config.trainer.get("progress_refresh_rate", 5000))
        callbacks += [
            ModelCheckpoint(
                dirpath=config.ckpt_dir,
                **config.checkpoint
            ),
            # CodeSnapshotCallback(
            #     config.code_dir, use_version=False
            # ),
            ConfigSnapshotCallback(
                config, config.config_dir, use_version=False
            ),
        ]
        if enable_progress_bar:
            callbacks.append(CustomProgressBar(refresh_rate=progress_refresh_rate))
        if not args.no_loggers:
            callbacks.append(LearningRateMonitor(logging_interval='step'))

    loggers = []
    if args.train and not args.no_loggers:
        loggers += [
            TensorBoardLogger(args.runs_dir, name=config.name, version=config.trial_name),
            CSVLogger(config.exp_dir, name=config.trial_name, version='csv_logs')
        ]
    if args.no_loggers:
        loggers = False
    
    if sys.platform == "win32":
        # does not support multi-gpu on windows
        strategy = "dp"
        assert n_gpus == 1
    elif n_gpus == 1:
        strategy = "auto"
    else:
        strategy = "ddp_find_unused_parameters_false"
        
    # if n_gpus == 1:
    #     strategy = "auto"
    # profiler = PyTorchProfiler(
    # "output_directory",  # Directory where the trace file will be saved
    # schedule=torch.profiler.schedule(wait=2, warmup=2, active=6, repeat=1),
    # on_trace_ready=torch.profiler.tensorboard_trace_handler("output_directory"),
    # record_shapes=True,
    # profile_memory=True,  # Set this to True if you're also interested in memory profiling
    # with_stack=True  # Captures the stack frames (source of the call)
    # )
    
    
    trainer_kwargs = dict(config.trainer)
    trainer_kwargs.pop('progress_refresh_rate', None)

    trainer = Trainer(
        devices=n_gpus,
        accelerator='gpu',
        callbacks=callbacks,
        logger=loggers,
        strategy=strategy,
        # profiler = "advanced",
        **trainer_kwargs
    )

    
    #NOTE: the checkpoints are actually loaded down here
    if args.train:
        if args.resume and not args.resume_weights_only:
            # FIXME: different behavior in pytorch-lighting>1.9 ?
            trainer.fit(system, datamodule=dm, ckpt_path=args.resume)
        else:
            trainer.fit(system, datamodule=dm)
        if bool(config.get("test_after_train", True)):
            trainer.test(system, datamodule=dm)
    elif args.validate:
        trainer.validate(system, datamodule=dm, ckpt_path=args.resume)
    elif args.test:
        trainer.test(system, datamodule=dm, ckpt_path=args.resume)
    elif args.predict:
        trainer.predict(system, datamodule=dm, ckpt_path=args.resume)


if __name__ == '__main__':
    main()
