import torch
import numpy as np


def compute_pose_metrics(g1: torch.Tensor, g2: torch.Tensor):
    """ Translation/Rotation metrics from se(3) """
    t1, q1 = g1.split([3, 3], -1)
    t2, q2 = g2.split([3, 3], -1)

    # convert radians to degrees
    r_err = (q1-q2).norm(dim=-1)
    t_err = (t1-t2).norm(dim=-1)
    return r_err, t_err


# def compute_depth_metrics(gt: torch.Tensor, pred: torch.Tensor):
#     """
#     # Accuracy Measures #
#     Computation of error metrics between predicted and ground truth depths
#     """
#     thresh = torch.max((gt / pred), (pred / gt))
#     a1 = (thresh < 1.25).float().mean()
#     a2 = (thresh < 1.25 ** 2).float().mean()
#     a3 = (thresh < 1.25 ** 3).float().mean()
#
#     rmse = (gt - pred) ** 2
#     rmse = torch.sqrt(rmse.mean())
#
#     rmse_log = (torch.log(gt) - torch.log(pred)) ** 2
#     rmse_log = torch.sqrt(rmse_log.mean())
#
#     abs_rel = torch.mean(torch.abs(gt - pred) / gt)
#     sq_rel = torch.mean((gt - pred) ** 2 / gt)
#
#     return {
#         "de/abs_rel": abs_rel,
#         "de/sq_rel": sq_rel,
#         "de/rms": rmse,
#         "de/log_rms": rmse_log,
#         "da/a1": a1,
#         "da/a2": a2,
#         "da/a3": a3,
#     }



def compute_depth_metrics(gt: torch.Tensor, pred: torch.Tensor):
    """
    # Accuracy Measures #
    Computation of error metrics between predicted and ground truth depths
    """
    # 找出地面真实深度图中值为 0 的部分的索引
    valid_indices = (gt != 0)
    nongt = np.nonzero(gt)


    nonga = nongt[:, 0]
    nonbb = nongt[:, 1]
    nonga_tensor = torch.tensor(nonga)
    nonbb_tensor = torch.tensor(nonbb)
    # print(pred.shape)
    pred = pred.squeeze()

    # 使用 nonga_tensor 和 nonbb_tensor 作为索引
    gt_valid = gt[nonga_tensor, nonbb_tensor]
    pred_valid = pred[nonga_tensor, nonbb_tensor]
    # print(gt_valid.shape,'ccccccc',pred_valid.shape)

    # # 将索引应用于地面真实深度图和预测深度图，以剔除值为 0 的部分
    # gt_valid = gt[valid_indices.expand_as(gt)]
    #
    # pred_valid = pred[valid_indices.expand_as(pred)]

    # 计算深度比值
    thresh = torch.max((gt_valid / pred_valid), (pred_valid / gt_valid))

    # 计算误差指标 a1、a2、a3
    a1 = (thresh < 1.25).float().mean()
    a2 = (thresh < 1.25 ** 2).float().mean()
    a3 = (thresh < 1.25 ** 3).float().mean()

    # 计算均方根误差（RMSE）
    rmse = (gt_valid - pred_valid) ** 2
    rmse = torch.sqrt(rmse.mean())

    # 计算对数均方根误差（log RMSE）
    rmse_log = (torch.log(gt_valid) - torch.log(pred_valid)) ** 2
    rmse_log = torch.sqrt(rmse_log.mean())

    # 计算绝对相对误差（absolute relative error）
    abs_rel = torch.mean(torch.abs(gt_valid - pred_valid) / gt_valid)

    # 计算平方相对误差（squared relative error）
    sq_rel = torch.mean((gt_valid - pred_valid) ** 2 / gt_valid)

    # 返回计算得到的误差指标
    return {
        "de/abs_rel": abs_rel,
        "de/sq_rel": sq_rel,
        "de/rms": rmse,
        "de/log_rms": rmse_log,
        "da/a1": a1,
        "da/a2": a2,
        "da/a3": a3,
    }



