import torch
import time
from tqdm import tqdm
from torch.cuda.amp import autocast
import torch.nn.functional as F
import numpy as np
import gc
from utils.util import AverageMeter

import torch.nn as nn

class InfoNCELoss(nn.Module):
    def __init__(self, ):
        super(InfoNCELoss, self).__init__()
        self.device = "cuda"
        self.temperature = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, inputs_q, inputs_k, label_smoothing=0.3): #0.3
        device = self.device
        n = inputs_q.size(0)

        normalized_inputs_q = inputs_q / torch.norm(inputs_q, dim=1, keepdim=True)
        normalized_inputs_k = inputs_k / torch.norm(inputs_k, dim=1, keepdim=True)

        # Compute similarity matrix
        sim_mat = torch.matmul(normalized_inputs_q, normalized_inputs_k.t()) * torch.exp(self.temperature)

        labels = torch.arange(n).to(device)
        loss_i = F.cross_entropy(sim_mat, labels, label_smoothing=label_smoothing)
        loss_t = F.cross_entropy(sim_mat.T, labels, label_smoothing=label_smoothing)
        loss = loss_i / 2 + loss_t / 2
        return loss

class AFOLoss(nn.Module):
    def __init__(self, delta=0.3, beta=0.05, gamma=5.0, eps=1e-6, clip_value=1e3):
        super(AFOLoss, self).__init__()
        self.delta = delta  # angle constraint strength
        self.beta = beta  # energy constraint strength
        self.gamma = gamma  # angle exponential factor
        self.eps = eps  # numerical stability
        self.clip_value = clip_value  # gradient clipping

    def forward(self, features):
        """
        features: [B, N, C] 特征张量
        """
        # feature normalization (hyperspherical projection)
        norms = torch.norm(features, p=2, dim=-1, keepdim=True)
        F_norm = features / (norms + self.eps)  # [B, N, C]

        # Pairwise cosine similarities
        gram_matrix = torch.bmm(F_norm, F_norm.transpose(1, 2))  # [B, N, N]

        # 2. soft angle constraint (log-sum-exp)
        mask = torch.eye(gram_matrix.size(1), dtype=torch.bool, device=gram_matrix.device)
        mask = ~mask.unsqueeze(0)  # [1, N, N]

        # consider only off-diagonal elements
        off_diag = gram_matrix.masked_select(mask)  # [B*N*(N-1)]
        off_diag = off_diag.view(gram_matrix.size(0), -1)  # [B, N*(N-1)]

        # logarithmic softening
        exp_sim = torch.exp(self.gamma * off_diag.abs())
        orth_loss = torch.log(1 + torch.mean(exp_sim, dim=1)) / self.gamma
        orth_loss = orth_loss.mean()

        # 3. logarithmic energy constraint
        diff = features.unsqueeze(2) - features.unsqueeze(1)  # [B, N, N, C]
        dist = torch.norm(diff, p=2, dim=-1) + self.eps  # [B, N, N]

        # safe distance calculation
        safe_dist = torch.clamp(dist, min=1e-3, max=self.clip_value)
        energy = torch.log(1 + 1 / safe_dist)  # [B, N, N]

        # take only the upper triangular part (to avoid redundant computation)
        triu_mask = torch.triu(torch.ones_like(energy), diagonal=1).bool()
        energy = energy.masked_select(triu_mask.unsqueeze(0))  # [B*N*(N-1)/2]
        energy = energy.view(gram_matrix.size(0), -1).mean(dim=1).mean()

        # adaptive weights (smoother dimension-aware modeling)
        B, N, C = features.shape
        dim_factor = torch.log(torch.tensor(C, dtype=torch.float32)) / N

        total_loss = dim_factor * (
                self.delta * orth_loss +
                self.beta * energy
        )

        return total_loss


def train(config, model, dataloader, loss_function, optimizer, scheduler=None, scaler=None):
    # set model train mode
    model.train()

    lossfunc2 = InfoNCELoss()
    lossfunc = AFOLoss()

    losses = AverageMeter()

    # wait before starting progress bar
    time.sleep(0.1)

    # Zero gradients for first step
    optimizer.zero_grad(set_to_none=True)

    step = 1

    if config.verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader

    # for loop over one epoch
    for query, reference, ids in bar:

        if scaler:
            with autocast():

                # data (batches) to device
                query = query.to(config.device)
                reference = reference.to(config.device)

                # Forward pass
                features1, features2, x1, x2 = model(query, reference)

                loss1 = lossfunc(x1.transpose(1,2))
                loss2 = lossfunc(x2.transpose(1,2))

                loss3 = loss_function(features1, features2)
                loss4 = lossfunc2(features1, features2)

                loss =loss1+loss2+loss3+loss4

                losses.update(loss.item())

            scaler.scale(loss).backward()

            # Gradient clipping
            if config.clip_grad:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_value_(model.parameters(), config.clip_grad)

                # Update model parameters (weights)
            scaler.step(optimizer)
            scaler.update()

            # Zero gradients for next step
            optimizer.zero_grad()

            # Scheduler
            if scheduler is not None:
                scheduler.step()

        else:

            # data (batches) to device
            query = query.to(config.device)
            reference = reference.to(config.device)

            # Forward pass
            features1, features2 = model(query, reference)
            loss = loss_function(features1, features2)
            losses.update(loss.item())

            # Calculate gradient using backward pass
            loss.backward()

            # Gradient clipping
            if config.clip_grad:
                torch.nn.utils.clip_grad_value_(model.parameters(), config.clip_grad)

                # Update model parameters (weights)
            optimizer.step()
            # Zero gradients for next step
            optimizer.zero_grad()

            # Scheduler
            if scheduler is not None:
                scheduler.step()

        if config.verbose:
            monitor = {"loss": "{:.4f}".format(loss.item()),
                       "loss_avg": "{:.4f}".format(losses.avg),
                       "lr": "{:.6f}".format(optimizer.param_groups[0]['lr'])}
            bar.set_postfix(ordered_dict=monitor)

        step += 1

    if config.verbose:
        bar.close()

    return losses.avg


def predict(config, model, dataloader):
    model.eval()

    # wait before starting progress bar
    time.sleep(0.1)

    if config.verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader

    img_features_list = []

    ids_list = []
    with torch.no_grad():

        for img, ids in bar:

            ids_list.append(ids)

            with autocast():

                img = img.to(config.device)
                img_feature = model(img)

                # normalize is calculated in fp32
                if config.normalize_features:
                    img_feature = F.normalize(img_feature, dim=-1)

            # save features in fp32 for sim calculation
            img_features_list.append(img_feature.to(torch.float32))

        # keep Features on GPU
        img_features = torch.cat(img_features_list, dim=0)
        ids_list = torch.cat(ids_list, dim=0).to(config.device)

    if config.verbose:
        bar.close()

    return img_features, ids_list


def evaluate(config, model, query_loader, gallery_loader, ranks=[1, 5, 10], step_size=1000, cleanup=True):
    print("Extract Features:")
    img_features_query, ids_query = predict(config, model, query_loader)
    img_features_gallery, ids_gallery = predict(config, model, gallery_loader)

    if len(ids_query) == 18198:  #Denseuav satellite
        ind = torch.where(ids_query == 2256)[0]
        ind = ind[0]
        print(ind)
        img_features_query = img_features_query[int(ind):]
        ids_query = ids_query[int(ind):]

    gl = ids_gallery.cpu().numpy()
    ql = ids_query.cpu().numpy()

    print("Compute Scores:")

    CMC = torch.IntTensor(len(ids_gallery)).zero_()
    ap = 0.0
    for i in tqdm(range(len(ids_query))):
        ap_tmp, CMC_tmp = eval_query(img_features_query[i], ql[i], img_features_gallery, gl)
        if CMC_tmp[0] == -1:
            continue
        CMC = CMC + CMC_tmp
        ap += ap_tmp

    AP = ap / len(ids_query) * 100

    CMC = CMC.float()
    CMC = CMC / len(ids_query)  # average CMC

    # top 1%
    top1 = round(len(ids_gallery) * 0.01)

    string = []

    for i in ranks:
        string.append('Recall@{}: {:.4f}'.format(i, CMC[i - 1] * 100))

    string.append('Recall@top1: {:.4f}'.format(CMC[top1] * 100))
    string.append('AP: {:.4f}'.format(AP))

    print(' - '.join(string))

    # cleanup and free memory on GPU
    if cleanup:
        del img_features_query, ids_query, img_features_gallery, ids_gallery
        gc.collect()

    return CMC[0]


def eval_query(qf, ql, gf, gl):
    score = gf @ qf.unsqueeze(-1)

    score = score.squeeze().cpu().numpy()

    # predict index
    index = np.argsort(score)  # from small to large
    index = index[::-1]

    # good index
    query_index = np.argwhere(gl == ql)
    good_index = query_index

    # junk index
    junk_index = np.argwhere(gl == -1)

    CMC_tmp = compute_mAP(index, good_index, junk_index)
    return CMC_tmp


def compute_mAP(index, good_index, junk_index):
    ap = 0
    cmc = torch.IntTensor(len(index)).zero_()
    if good_index.size == 0:  # if empty
        cmc[0] = -1
        return ap, cmc

    # remove junk_index
    mask = np.in1d(index, junk_index, invert=True)
    index = index[mask]

    # find good_index index
    ngood = len(good_index)
    mask = np.in1d(index, good_index)
    rows_good = np.argwhere(mask == True)
    rows_good = rows_good.flatten()

    cmc[rows_good[0]:] = 1
    for i in range(ngood):
        d_recall = 1.0 / ngood
        precision = (i + 1) * 1.0 / (rows_good[i] + 1)
        if rows_good[i] != 0:
            old_precision = i * 1.0 / rows_good[i]
        else:
            old_precision = 1.0
        ap = ap + d_recall * (old_precision + precision) / 2

    return ap, cmc
