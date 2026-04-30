import numpy as np
import torch
import warnings
from ts_benchmark.utils.model_io import ModelIOManager
warnings.filterwarnings('ignore')


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0, pretrain_model_path=None):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.pretrain_model_path = pretrain_model_path
    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        self.check_point = model.state_dict()
        self.val_loss_min = val_loss
        model_io = ModelIOManager()
        model_io.save_model(model, self.pretrain_model_path)


def linear_amplitude_calibration(y_hat, y, q=0.6, per_channel=True, eps=1e-8):
    """
    Fit y ≈ a * y_hat + b on low-error samples, then apply to y_hat.
    """
    err = torch.abs(y_hat - y)

    if per_channel:
        thr = torch.quantile(err, q, dim=1, keepdim=True)
    else:
        thr = torch.quantile(err.reshape(err.size(0), -1), q, dim=1).reshape(-1, 1, 1)

    subset = (err <= thr).float()

    denom = subset.sum(dim=1, keepdim=True).clamp_min(1.0)
    yhat_mean = (y_hat * subset).sum(dim=1, keepdim=True) / denom
    y_mean = (y * subset).sum(dim=1, keepdim=True) / denom

    cov = (((y_hat - yhat_mean) * (y - y_mean)) * subset).sum(dim=1, keepdim=True) / denom
    var = ((((y_hat - yhat_mean) ** 2)) * subset).sum(dim=1, keepdim=True) / denom

    a = cov / (var + eps)
    b = y_mean - a * yhat_mean

    return a * y_hat + b


def adjust_learning_rate(optimizer, scheduler, epoch, args, printout=True):
    """Adjust learning rate based on schedule."""
    # lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == 'constant':
        lr_adjust = {epoch: args.learning_rate}
    elif args.lradj == '3':
        lr_adjust = {epoch: args.learning_rate if epoch < 10 else args.learning_rate*0.1}
    elif args.lradj == '4':
        lr_adjust = {epoch: args.learning_rate if epoch < 15 else args.learning_rate*0.1}
    elif args.lradj == '5':
        lr_adjust = {epoch: args.learning_rate if epoch < 25 else args.learning_rate*0.1}
    elif args.lradj == '6':
        lr_adjust = {epoch: args.learning_rate if epoch < 5 else args.learning_rate*0.1}
    elif args.lradj == 'TST':
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}

    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        if printout:
            print('Updating learning rate to {}'.format(lr)) 
