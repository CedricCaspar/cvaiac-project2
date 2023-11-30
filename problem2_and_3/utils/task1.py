import numpy as np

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
        x, y, z = row[0:3]
        h, w, l = row[3:6]
        ry = row[6]

        R_y = np.matrix([
                [np.cos(ry), 0, np.sin(ry)],
                [0, 1, 0],
                [-np.sin(ry), 0, np.cos(ry)]
            ])

        location = np.array([x, y, z])

        dimensions = np.array([l*np.array([1,0,0]), h*np.array([0,1,0]), w*np.array([0,0,1])])
        dimensions = np.dot(dimensions, R_y) # We rotate the cars
        
        p0 = location+dimensions[0]+dimensions[1]/2+dimensions[2]/2
        p1 = location+dimensions[0]-dimensions[1]/2+dimensions[2]/2
        p2 = location+dimensions[0]-dimensions[1]/2-dimensions[2]/2
        p3 = location+dimensions[0]+dimensions[1]/2-dimensions[2]/2

        p4 = location+dimensions[1]/2+dimensions[2]/2
        p5 = location-dimensions[1]/2+dimensions[2]/2
        p6 = location-dimensions[1]/2-dimensions[2]/2
        p7 = location+dimensions[1]/2-dimensions[2]/2

        points = np.array([p0, p1, p2, p3, p4, p5, p6, p7])
        
        points = points.reshape((-1,3))
        corners.append(points)
    corners = np.array(corners)
    print(corners.shape)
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
    # fast check: can the two shapes even intersect
    print(pred[0])
    print(target[0])
    label2corners(pred)
    pass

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
    # Are the targets and predicitons already matched up?
    iou = get_iou(pred, target)

    print("================")
    


    pass