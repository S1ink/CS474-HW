"""Fast runner for the HW6 experiments (default run, batch sweep, LR sweep).

Uses LeNet from solution.py and helper.set_random, and mirrors helper.train /
helper.test exactly (CrossEntropyLoss, SGD momentum 0.9, same normalization,
shuffled train set, final-epoch test accuracy). Two things make it faster:
  1. CSV images are decoded once and cached to data/cifar10_cache.pt
     (helper.py re-parses + PNG-decodes every image on every epoch).
  2. Training runs on the GPU when one is available.
main.py / helper.py are untouched.

Usage:
  python run_experiments.py                 # all experiments
  python run_experiments.py --only default  # one group: default | batch | lr
"""
import argparse
import ast
import json
import os
import time
from io import BytesIO

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image

from helper import set_random
from solution import LeNet, get_args

CACHE = './data/cifar10_cache.pt'
OUT = './results'
BATCHES = [8, 16, 32, 64]
LRS = [0.01, 0.001, 0.0001, 0.00001]


def decode_csv(path):
    df = pd.read_csv(path)
    imgs = np.stack([
        np.array(Image.open(BytesIO(ast.literal_eval(s)['bytes'])).convert('RGB'))
        for s in df['img']])                                   # N x 32 x 32 x 3 uint8
    return torch.from_numpy(imgs), torch.from_numpy(df['label'].values)


def load_tensors(device):
    if not os.path.exists(CACHE):
        print('Decoding CSVs once (cached afterwards)...')
        xtr, ytr = decode_csv('./data/train.csv')
        xte, yte = decode_csv('./data/test.csv')
        torch.save({'xtr': xtr, 'ytr': ytr, 'xte': xte, 'yte': yte}, CACHE)
    d = torch.load(CACHE)

    def prep(x):  # == ToTensor() then Normalize((.5,.5,.5),(.5,.5,.5))
        x = x.permute(0, 3, 1, 2).float().div(255)
        return ((x - 0.5) / 0.5).to(device)
    return prep(d['xtr']), d['ytr'].long().to(device), prep(d['xte']), d['yte'].long().to(device)


def batches(x, y, bs, shuffle, gen=None):
    idx = torch.randperm(len(x), generator=gen, device='cpu').to(x.device) if shuffle \
        else torch.arange(len(x), device=x.device)
    for i in range(0, len(x), bs):          # keeps the last partial batch, like DataLoader
        j = idx[i:i + bs]
        yield x[j], y[j]


def evaluate(net, x, y, bs):
    net.eval()
    correct = 0
    with torch.no_grad():
        for xb, yb in batches(x, y, bs, shuffle=False):
            correct += (net(xb).argmax(1) == yb).sum()
    return 100 * correct.item() / len(x)


def run(name, data, batch, lr, epochs, seed, device):
    xtr, ytr, xte, yte = data
    set_random(seed)                         # same init as main.py
    args = get_args()
    args.batch, args.lr, args.num_epochs = batch, lr, epochs
    net = LeNet(args).to(device)
    gen = torch.Generator().manual_seed(seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    hist = {'train_loss': [], 'train_acc': [], 'test_acc': []}
    t0 = time.time()
    for epoch in range(epochs):
        net.train()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        n_batches = 0
        for xb, yb in batches(xtr, ytr, batch, shuffle=True, gen=gen):
            optimizer.zero_grad()
            out = net(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach()
            correct += (out.argmax(1) == yb).sum()
            n_batches += 1
        hist['train_loss'].append(loss_sum.item() / n_batches)
        hist['train_acc'].append(100 * correct.item() / len(xtr))
        hist['test_acc'].append(evaluate(net, xte, yte, batch))
        print(f'  [{name}] epoch {epoch:2d}  loss {hist["train_loss"][-1]:.3f}  '
              f'train {hist["train_acc"][-1]:6.2f}%  test {hist["test_acc"][-1]:6.2f}%')
    return {'name': name, 'batch': batch, 'lr': lr, 'epochs': epochs,
            'final_test_acc': hist['test_acc'][-1],
            'best_test_acc': max(hist['test_acc']),
            'best_epoch': int(np.argmax(hist['test_acc'])),
            'final_train_acc': hist['train_acc'][-1],
            'final_train_loss': hist['train_loss'][-1],
            'seconds': round(time.time() - t0, 1), **hist}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--only', choices=['default', 'batch', 'lr'])
    p.add_argument('--lr-batch', type=int, default=None,
                   help='batch size for the LR sweep (default: best from batch sweep)')
    cli = p.parse_args()
    d = get_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device)
    data = load_tensors(device)
    os.makedirs(OUT, exist_ok=True)
    path = f'{OUT}/results.json'
    results = json.load(open(path)) if os.path.exists(path) else {}

    def go(group, name, batch, lr):
        print(f'== {group}: batch={batch} lr={lr}')
        r = run(name, data, batch, lr, d.num_epochs, d.seed, device)
        results.setdefault(group, {})[name] = r
        json.dump(results, open(path, 'w'), indent=1)
        print(f'   -> final test acc {r["final_test_acc"]:.2f}% ({r["seconds"]}s)')

    if cli.only in (None, 'default'):
        go('default', 'default', d.batch, d.lr)
    if cli.only in (None, 'batch'):
        for b in BATCHES:
            go('batch', f'batch={b}', b, d.lr)
    if cli.only in (None, 'lr'):
        lr_batch = cli.lr_batch
        if lr_batch is None:
            sweep = results.get('batch', {})
            lr_batch = max(sweep.values(), key=lambda r: r['final_test_acc'])['batch'] \
                if sweep else d.batch
        for lr in LRS:
            # an explicit --lr-batch is saved as its own group so it doesn't overwrite the tuned sweep
            go('lr' if cli.lr_batch is None else f'lr_batch{lr_batch}', f'lr={lr:g}', lr_batch, lr)

    import summarize
    summarize.main()


if __name__ == '__main__':
    main()
