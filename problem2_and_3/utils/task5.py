import numpy as np

from utils.task1 import get_iou

def nms(pred, score, threshold):
    '''
    Task 5
    Implement NMS to reduce the number of predictions per frame with a threshold
    of 0.1. The IoU should be calculated only on the BEV.
    input
        pred (N,7) 3D bounding box with (x,y,z,h,w,l,ry)
        score (N,) confidence scores
        threshold (float) upper bound threshold for NMS
    output
        s_f (M,7) 3D bounding boxes after NMS
        c_f (M,1) corresopnding confidence scores
    '''
     # copy pred into sp such that we do not change pred and change y to 0 and h to 1 as explained in the task description
    sp = pred.copy()
    sp[:,1] = 0
    sp[:,3] = 1
    
    # copy pred into pred_unchanged such that we have an version of pred that has the original y and h values
    pred_unchanged = pred.copy()
    
    s_f = []
    c_f = []
    while sp.shape[0] > 0:

        # get the highest score index
        max_score_idx = np.argmax(score)
        
        # get the highest score prediction for the changed and unchanged pred. Former we need to calculate the iou, latter we need to return
        max_score_pred = np.array([sp[max_score_idx]])
        max_score_pred_unchanged = pred_unchanged[max_score_idx]
        
        # append the prediction with hightest score and also the highest score itself to the return arrays
        s_f.append(max_score_pred_unchanged)
        c_f.append([score[max_score_idx]])
                
        # remove the prediction with hightest score from the arrays
        sp = np.delete(sp, max_score_idx, axis=0)
        score = np.delete(score, max_score_idx, axis=0)
        pred_unchanged = np.delete(pred_unchanged, max_score_idx, axis=0)
        
        # get the iou of prediction with heighest score with all other predictions
        iou = get_iou(max_score_pred, sp)

        # get the indices of the predictions with iou above the threshold
        indices = np.argwhere(iou >= threshold)[:,-1]

        # remove the predictions and scores with iou above the threshold
        sp = np.delete(sp, indices, axis=0)
        score = np.delete(score, indices, axis=0)
        pred_unchanged = np.delete(pred_unchanged, indices, axis=0)

    return np.array(s_f), np.array(c_f)