import numpy as np
from shapely.geometry import Polygon, LineString
import math

def label2corners(label):
    '''
    Task 1
    input
        label (N,7) 3D bounding box with (x,y,z,h,w,l,ry)
    output
        corners (N,8,3) corner coordinates in the rectified reference frame
    '''
    corners = []

    for row in label:
        location = np.array(row[0:3])
        height, width, length = row[3:6]
        rot_y = row[6]

        R_y = np.matrix([
            [np.cos(rot_y), 0, np.sin(rot_y)],
            [0, 1, 0],
            [-np.sin(rot_y), 0, np.cos(rot_y)]
        ])
        
        dimensions = np.matrix([[length, 0, 0], [0, -height, 0], [0, 0, width]])
        
        # rotate around y axis
        dimensions = np.dot(dimensions, R_y)
        
        # compute the corners of the bounding box in cam0 coordinates
        # lower 4 points
        p0 = location + dimensions[0]/2 + dimensions[2]/2
        p1 = location + dimensions[0]/2 - dimensions[2]/2
        p2 = location - dimensions[0]/2 - dimensions[2]/2
        p3 = location - dimensions[0]/2 + dimensions[2]/2
        
        # upper 4 points
        p4 = location + dimensions[0]/2 + dimensions[1] + dimensions[2]/2
        p5 = location + dimensions[0]/2 + dimensions[1] - dimensions[2]/2
        p6 = location - dimensions[0]/2 + dimensions[1] - dimensions[2]/2
        p7 = location - dimensions[0]/2 + dimensions[1] + dimensions[2]/2
        
        points = np.array([p0, p1, p2, p3, p4, p5, p6, p7])
        
        points = points.reshape((-1,3))
        corners.append(points)
    corners = np.array(corners)
    return corners

def get_iou(pred, target, verbose=False):
    '''
    Task 1
    input
        pred (N,7) 3D bounding box corners
        target (N,7) 3D bounding box corners -> (M,7)?
    output
        iou (N,M) pairwise 3D intersection-over-union
    '''
    N = pred.shape[0]
    M = target.shape[0]
    total_iou = np.zeros((N,M))
    
    # convert the labels to corners
    pred_corners = label2corners(pred)
    target_corners = label2corners(target) 
    
    # get the bottom faces of the bounding boxes
    pred_3d_bottom_faces = pred_corners[:,0:4,:]
    pred_2d_bottom_faces = np.delete(pred_3d_bottom_faces, 1, 2)
    
    target_3d_bottom_faces = target_corners[:,0:4,:]
    target_2d_bottom_faces = np.delete(target_3d_bottom_faces, 1, 2)
    
    target_polygon_list = []
    target_line_list = []
    target_volume_list = []
    
    # precompute the target polygons, lines and volumes
    for i in range(M):
        target_polygon_list.append(Polygon(target_2d_bottom_faces[i]))
        target_line_list.append(LineString([(target_corners[i][0][1], 0), (target_corners[i][4][1], 0)]))
        target_volume_list.append(target[i][3] * target[i][4] * target[i][5])
        
    for i in range(N):
        # compute the prediction polygon, line and volume
        pred_polygon = Polygon(pred_2d_bottom_faces[i])
        line1 = LineString([(pred_corners[i][0][1], 0), (pred_corners[i][4][1], 0)])
        volume_pred = pred[i][3] * pred[i][4] * pred[i][5]
        
        # loop over all target polygons
        for j in range(M):
            # Find the intersecting area
            intersection_area = pred_polygon.intersection(target_polygon_list[j]).area
                
            # if intersection area is 0 then the IoU is always 0
            if intersection_area == 0:
                total_iou[i][j] = 0
                continue
            
            # calculate y intersection height
            intersection_y = line1.intersection(target_line_list[j])
            intersection_height = 0 if intersection_y.is_empty else intersection_y.length
                            
            # if intersection_height is 0 then the IoU is always 0
            if intersection_height == 0:
                total_iou[i][j] = 0
                continue
            
            intersection_volume = intersection_area * abs(intersection_height)

            # Find the union volume
            union_volume = volume_pred + target_volume_list[j] - intersection_volume

            # Compute IoU
            if union_volume == 0:
                iou = 0
            else:
                iou = intersection_volume / union_volume

            total_iou[i][j] = iou
            
    return total_iou

def compute_recall(pred, target, threshold):
    '''
    Task 1
    input
        pred (N,7) proposed 3D bounding box labels
        target (M,7) ground truth 3D bounding box labels
        threshold (float) threshold for positive samples
    output
        recall (float) recall for the scene
    '''
    # compute the iou matrix
    iou = get_iou(pred, target)
    
    # test if any of the pred iou values is above the threshold => TP, else FN     
    res = np.any(iou >= threshold, axis=0)
    TP = np.sum(res)
    FN = res.shape[0] - TP

    recall  = TP / (TP + FN)

    return recall
    

if __name__ == '__main__':
    print("!---------------------------------------------------!")    
    print("!Tests run manually!")
    # (N,7) 3D bounding box with (x,y,z,h,w,l,ry)

    gt=np.array([[0,5,0,10,1,1,0], [0,0,0,10,1,1,0]])
    pred=np.array([[0,0,0,10,1,1,0], [0,0,0,10,1,1,np.pi/2], [0,0,0,10,1,1,np.pi/3]])
    
    #gt = np.array([[0.5,0,0.5, 1, math.sqrt(2), math.sqrt(2), 0]])
    #pred = np.array([[0,0,0,1,1,1,0]])
    
    #print(get_iou(pred=pred, target=gt, verbose=True))
    print(compute_recall(pred=pred, target=gt, threshold=0.5))

   