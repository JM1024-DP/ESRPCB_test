import argparse
from config import ESRPCBConfig

def parse_args() -> ESRPCBConfig:
    p = argparse.ArgumentParser(description="ESRPCB_C / ESRPCB_S — OOP training script")
    p.add_argument('--train-lr', type=str, default=None)
    p.add_argument('--train-hr', type=str, required=True)
    p.add_argument('--val-lr', type=str, default=None)
    p.add_argument('--val-hr', type=str, default=None)
    p.add_argument('--variant', type=str, choices=['canny', 'sobel'], default='canny')
    p.add_argument('--canny-low', type=int, default=100)
    p.add_argument('--canny-high', type=int, default=200)
    p.add_argument('--scale', type=int, default=4)
    p.add_argument('--patch', type=int, default=196)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--nf', type=int, default=64)
    p.add_argument('--num-blocks', type=int, default=16)
    p.add_argument('--save-dir', type=str, default='./runs')
    p.add_argument('--seed', type=int, default=1337)
    args = p.parse_args()
    return ESRPCBConfig(
        train_lr=args.train_lr,
        train_hr=args.train_hr,
        val_lr=args.val_lr,
        val_hr=args.val_hr,
        variant=args.variant,
        canny_low=args.canny_low,
        canny_high=args.canny_high,
        scale=args.scale,
        nf=args.nf,
        num_blocks=args.num_blocks,
        patch=args.patch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        save_dir=args.save_dir,
    )