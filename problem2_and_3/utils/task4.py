import torch
import torch.nn as nn

class RegressionLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.loss = nn.SmoothL1Loss()

    def forward(self, pred, target, iou):
        '''
        Task 4.a
        We do not want to define the regression loss over the entire input space.
        While negative samples are necessary for the classification network, we
        only want to train our regression head using positive samples. Use 3D
        IoU ≥ 0.55 to determine positive samples and alter the RegressionLoss
        module such that only positive samples contribute to the loss.
        input
            pred (N,7) predicted bounding boxes
            target (N,7) target bounding boxes
            iou (N,) initial IoU of all paired proposal-targets
        useful config hyperparameters
            self.config['positive_reg_lb'] lower bound for positive samples
        '''
        
        # compute mask
        iou_mask = iou >= self.config['positive_reg_lb']
        
        # apply mask
        pred_masked = pred[iou_mask]
        target_masked = target[iou_mask]
        
        # if all the iou are smaller than the positive regression lower bound we need to return 0 (This was said in the tutorial session) 
        if(pred_masked.shape[0] == 0):
            return torch.tensor(0.0)
        
        # compute losses as mentioned in task description

        loss_location = self.loss(pred_masked[:,:3].float(), target_masked[:,:3].float())
        loss_size = self.loss(pred_masked[:,3:6].float(), target_masked[:,3:6].float())
        loss_rotation = self.loss(pred_masked[:,6].float(), target_masked[:,6].float())
        
        return loss_location + 3 * loss_size + loss_rotation

class ClassificationLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.loss = nn.BCELoss()

    def forward(self, pred, iou):
        '''
        Task 4.b
        Extract the target scores depending on the IoU. For the training
        of the classification head we want to be more strict as we want to
        avoid incorrect training signals to supervise our network.  A proposal
        is considered as positive (class 1) if its maximum IoU with ground
        truth boxes is ≥ 0.6, and negative (class 0) if its maximum IoU ≤ 0.45.
            pred (N,7) predicted bounding boxes
            iou (N,) initial IoU of all paired proposal-targets
        useful config hyperparameters
            self.config['positive_cls_lb'] lower bound for positive samples
            self.config['negative_cls_ub'] upper bound for negative samples
        '''
        target_scores = torch.zeros_like(iou)
        
        # compute different masks
        mask_1 = iou >= self.config['positive_cls_lb']
        mask_0 = iou <= self.config['negative_cls_ub']
        complete_mask = mask_1 | mask_0
        
        # compute target scores
        target_scores[mask_1] = 1.0
        target_scores[mask_0] = 0.0
        
        # apply complete mask to remove samples with iou between 0.45 and 0.6
        target_scores = target_scores[complete_mask]
        pred = pred[complete_mask].squeeze()
        
        return self.loss(pred.float(), target_scores.float())