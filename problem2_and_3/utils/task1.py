import numpy as np
from shapely.geometry import Polygon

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
        
        dimensions = [length*np.array([1,0,0]), height*np.array([0,-1,0]), width*np.array([0,0,1])]
        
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

def get_iou(pred, target):
    '''
    Task 1
    input
        pred (N,7) 3D bounding box corners
        target (N,7) 3D bounding box corners
    output
        iou (N,M) pairwise 3D intersection-over-union
    '''
    N = pred.shape[0]
    M = target.shape[0]
    total_iou = np.zeros((N,M))
    pred_corners = label2corners(pred)
    target_corners = label2corners(target)  #FIXME eventually write a custom funciton which only returns 2d points

    #TODO evtl pre-compute the lists of N and M
    for i in range(N):
        for j in range(M):
            # This is very messy: I take the x and z coords of each point, ignore the y component
            pred_list = [tuple([point[0],point[2]]) for point in pred_corners[i][0:4]]
            target_list = [tuple([point[0], point[2]]) for point in target_corners[j][0:4]]

            shape1_polygon = Polygon(pred_list)
            shape2_polygon = Polygon(target_list)

            # print(shape1_polygon)
            # print(shape2_polygon)
            #FIXME there is something wired with the height of cars. I thought we assume they are all on the same plane

            # Find the intersecting area
            intersection_area = shape1_polygon.intersection(shape2_polygon).area

            # Find the union area
            union_area = shape1_polygon.union(shape2_polygon).area

            #print("Intr: ", intersection_area, " | U: ", union_area)

            # Compute IoU
            # FIXME account for height, by taking minimum of the two heights for intersection
            if union_area == 0:
                iou = 0
            else:
                iou = intersection_area / union_area
            total_iou[i][j] = iou
    #print(total_iou)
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
    N = pred.shape[0]
    M = target.shape[0]
    #print("Pred: ",pred.shape, "| Targ: ",target.shape)
    print("MIN: ",min(N,M))
    iou = get_iou(pred, target)


    # -------------- FIXME all below is WRONG WRONG WRONG and only used for debugging
    # get max iou for each target (unique?)
    max_values_per_column = np.max(iou, axis=0)
    TP = 0
    FN = 0
    for entry in max_values_per_column:
        if entry>threshold:
            TP+=1
        else:
            FN+=1


    recall  =TP/(TP+FN)

    print("================")

    return recall
    


    pass