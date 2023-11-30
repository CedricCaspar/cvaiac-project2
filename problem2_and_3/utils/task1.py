import numpy as np
from shapely.geometry import Polygon, LineString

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

def get_iou(pred, target, verbose=False):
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

            if verbose:
                print(f'Pred {i} vs GT {j} | {pred[i]}, {target[j]}')
                print(pred_corners[i])
                print(target_corners[j])

            pred_list = [tuple([point[0],point[2]]) for point in pred_corners[i][0:4]]
            target_list = [tuple([point[0], point[2]]) for point in target_corners[j][0:4]]

            shape1_polygon = Polygon(pred_list)
            shape2_polygon = Polygon(target_list)

            # print(shape1_polygon)
            # print(shape2_polygon)

            # Find the intersecting area
            intersection_area = shape1_polygon.intersection(shape2_polygon).area
            if verbose:
                print(f'Intersection area: {intersection_area}')
            # if intersection area is 0 then the IoU is always 0
            #if intersection_area == 0:
            #    total_iou[i][j] = 0
            #    continue
            
            # calculate y intersection
            line1 = LineString([(pred_corners[i][0][1], 0), (pred_corners[i][4][1], 0)])
            line2 = LineString([(target_corners[j][0][1], 0), (target_corners[j][4][1], 0)])
            
            intersection_y = line1.intersection(line2)
            y_offset = 0 if intersection_y.is_empty else intersection_y.length
            if verbose:
                print(f'Line1: {line1}, Line2: {line2} | Intersection line: {intersection_y}')
                print(f'Intersection length: {y_offset}')
                            
            # if y_offset is 0 then the IoU is always 0
            #if y_offset == 0:
            #    total_iou[i][j] = 0
            #    continue
            
            intersection_volume = intersection_area * abs(y_offset)
            if verbose:
                print(f'Intersection volume: {intersection_volume}')
            # Find the union volume
            volume_pred = pred[i][3] * pred[i][4] * pred[i][5]
            volume_target = target[j][3] * target[j][4] * target[j][5]
            
            union_volume = volume_pred + volume_target - intersection_volume
            if verbose:
                print(f'Pred volume: {volume_pred}')
                print(f'Target volume: {volume_target}')
                print(f'Union volume: {union_volume}')


            #print("Intr: ", intersection_area, " | U: ", union_area)

            # Compute IoU
            if union_volume == 0:
                iou = 0
            else:
                iou = intersection_volume / union_volume
            if verbose:
                print(f'Result: {iou}')
                print("!---------------------------------------------------!")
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
    #print("MIN: ",min(N,M))
    iou = get_iou(pred, target)
    
    TP = 0
    FN = 0
    for i in range(N):
        max_iou = np.max(iou[i])
        if max_iou>=threshold:
            TP+=1

    for i in range(M):
        max_iou = np.max(iou[:,i])
        if max_iou<threshold:
            FN+=1
            
    recall  =TP/(TP+FN)

    #print("================")

    return recall
    


    pass

if __name__ == '__main__':
    print("!---------------------------------------------------!")    
    print("!Tests run manually!")
    # (N,7) 3D bounding box with (x,y,z,h,w,l,ry)

    gt=np.array([[0,5,0,10,1,1,0], [0,0,0,10,1,1,0]])
    pred=np.array([[0,0,0,10,1,1,0], [0,0,0,10,1,1,np.pi/2], [0,0,0,10,1,1,np.pi/3]])
    print(get_iou(pred=pred, target=gt, verbose=True))
