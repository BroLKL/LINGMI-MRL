from tools.trainers.endodepth import plEndoDepth
from tools.options.endodepth import EndoDepthOptions
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
import json
import torch
from pytorch_dcsaunet import LKLmodel
options = EndoDepthOptions()
options.parser.add_argument('--config', type=str, help='path to config json', required=True)



def compute_depth(disp_net, tgt_img, ref_imgs):
    tgt_depth = [1 / disp for disp in disp_net(tgt_img)]

    ref_depths = []
    for ref_img in ref_imgs:
        ref_depth = [1 / disp for disp in disp_net(ref_img)]
        ref_depths.append(ref_depth)

    return tgt_depth, ref_depths
if __name__ == "__main__":

    opt = options.parse()
    args_dict = vars(opt)
    with open(opt.config, 'r') as config_file:
        args_dict.update(json.load(config_file))
    model = LKLmodel.MyPLModel(options=opt, verbose=2).to("cuda")

    train_loader = DataLoader(
        model.train_set, opt.batch_size, shuffle=True,
        num_workers=opt.num_workers, pin_memory=True, drop_last=False
    )

    logger = TensorBoardLogger(save_dir='.')
    checkpoint = ModelCheckpoint(monitor="train_loss")
    early_stop = EarlyStopping(monitor="train_loss",
                               min_delta=1e-8, patience=5, mode="min",
                               stopping_threshold=1e-5, divergence_threshold=10, verbose=False)
    trainer = pl.Trainer(max_epochs=opt.num_epochs,
                         precision=32, limit_train_batches=0.2,
                         callbacks=[checkpoint, early_stop],
                         logger=logger,gpus=1)
    trainer.fit(model, train_loader)








