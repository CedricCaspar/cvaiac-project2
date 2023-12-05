import numpy as np
from .task1 import label2corners
import random


def enlarge_box(pred, delta=1.0):
    #copy to not change the original
    enlarged_pred = pred.copy()
    
    # enlarge the bounding box by delta on all sides (in meters)
    enlarged_pred[:, 3:6] += delta*2 
    # change the center of the bounding box such that it is still in the middle of the bottom face of the enlarged box (+ since the y axis is inverted)
    enlarged_pred[:, 1] += delta
    
    return enlarged_pred
    
def point_in_box(point, corners, verbose=False): 
    if(verbose):
        print("-------------------------------------")
        print("point: ", point)
    # if points is below the y value of the bottom face or above the y value of the top face -> return false
    if point[1] > corners[0][1] or point[1] < corners[4][1]:
        if(verbose):
            print("point is not in box because of y value")
        return False
    
    c1 = corners[1]
    c2 = corners[2]
    c3 = corners[3]
    
    u = c1 - c2
    v = c3 - c2
    
    if np.sign(np.dot(u, c1) - np.dot(u, point)) * np.sign(np.dot(u, c2) - np.dot(u, point)) > 0:
        #print("np.sign(np.dot(u,c1) - np.dot(u, point)): ", np.sign(np.dot(u,c1) - np.dot(u, point)))
        #print("np.sign(np.dot(u,c2) - np.dot(u, point)): ", np.sign(np.dot(u,c2) - np.dot(u, point)))
        if(verbose):
            print("point is not in box because of x value")
        return False
    
    if np.sign(np.dot(v, c3) - np.dot(v, point)) * np.sign(np.dot(v, c2) - np.dot(v, point)) > 0:
        if(verbose):
            print("point is not in box because of z value")
        return False
    
    return True

def inside_test(point , cube3d):
    """
    cube3d  =  numpy array of the shape (8,3) with coordinates in the clockwise order. first the bottom plane is considered then the top one.
    points = array of points with shape (N, 3).

    Returns the indices of the points array which are outside the cube3d
    """
    #print(point)
    t1,t2,t3,t4,b1,b2,b3,b4 = cube3d
    
    '''
    print("b1: ", b1)
    print("b2: ", b2)
    print("b3: ", b3)
    print("b4: ", b4)
    print("t1: ", t1)
    print("t2: ", t2)
    print("t3: ", t3)
    print("t4: ", t4)
    '''

    dir1 = (t3-b3)
    size1 = np.linalg.norm(dir1)
    dir1 = dir1 / size1

    dir2 = (b2-b3)
    size2 = np.linalg.norm(dir2)
    dir2 = dir2 / size2

    dir3 = (b4-b3)
    size3 = np.linalg.norm(dir3)
    dir3 = dir3 / size3

    cube3d_center = (b3 + t1)/2.0

    dir_vec = point - cube3d_center
    
    if(np.absolute(np.dot(dir_vec, dir1)) * 2 > size1):
        return False
    if(np.absolute(np.dot(dir_vec, dir2)) * 2 > size2):
        return False
    if(np.absolute(np.dot(dir_vec, dir3)) * 2 > size3):
        return False

    #res1 = np.where( (np.absolute(np.dot(dir_vec, dir1)) * 2) > size1 )[0]
    #res2 = np.where( (np.absolute(np.dot(dir_vec, dir2)) * 2) > size2 )[0]
    #res3 = np.where( (np.absolute(np.dot(dir_vec, dir3)) * 2) > size3 )[0]

    return True

def point_in_box_all(points, corners, verbose=False):
    #TODO maybe it is faster to do the y check also with the others?, but i think probably not 
    # calculate if point is below the y value of the bottom face or above the y value of the top face for all points simultaneously
    y_mask = np.logical_and(points[:,1] <= corners[0][1], points[:,1] >= corners[4][1])
    
    c1 = corners[1]
    c2 = corners[2]
    c3 = corners[3]
    u = c1 - c2
    v = c3 - c2
    
    dot_u_c1 = np.dot(u, c1)
    dot_u_c2 = np.dot(u, c2)
    dot_v_c3 = np.dot(v, c3)
    dot_v_c2 = np.dot(v, c2)
    
    dot_u_points = np.dot(points, u)
    dot_v_points = np.dot(points, v)
    
    '''print("points.shape: ", points.shape)
    print("u.shape: ", u.shape)
    
    dot_u_points = np.dot(points, u)
    
    print("dot_u_points.shape: ", dot_u_points.shape)
    
    test = dot_u_c1 - dot_u_points
    
    print("test.shape: ", test.shape)
    '''
    # calculate if point is in the box for all points simultaneously
    uv_mask = np.logical_and(np.sign(dot_u_c1 - dot_u_points) * np.sign(dot_u_c2 - dot_u_points) <= 0, 
                                np.sign(dot_v_c3 - dot_v_points) * np.sign(dot_v_c2 - dot_v_points) <= 0)
    
    
    complete_mask = np.logical_and(y_mask, uv_mask)
          
    return complete_mask

def points_in_box_all_all(points, corners_array, verbose=False):
    
    # calculate if point is below the y value of the bottom face or above the y value of the top face for all points and corners simultaneously
    y_mask = np.logical_and(points[:,1,np.newaxis] <= corners_array[:,0,1], points[:,1,np.newaxis] >= corners_array[:,4,1])
    #print("y_mask.shape: ", y_mask.shape)
    
    c1 = corners_array[:,1]
    c2 = corners_array[:,2]
    c3 = corners_array[:,3]
    
    u = c1 - c2
    v = c3 - c2
    
    dot_u_c1 = np.einsum('ij,ij->i', c1, u) # c1: (100,3), u: (100,3) -> (100,)
    dot_u_c2 = np.einsum('ij,ij->i', c2, u)
    dot_v_c3 = np.einsum('ij,ij->i', c3, v)
    dot_v_c2 = np.einsum('ij,ij->i', c2, v)
    
    #print("dot_u_c1.shape: ", dot_u_c1.shape)
    
    dot_u_points = np.einsum('ij,kj->ik', points, u) # u: (100,3), points: (16384,3) -> (16384,100)
    #print("dot_u_points.shape: ", dot_u_points.shape)
    dot_v_points = np.einsum('ij,kj->ik', points, v)
    
    test = dot_u_c1 - dot_u_points
    '''print("test.shape: ", test.shape)
    print("dot_u_c1[0]", dot_u_c1[0])
    print("dot_u_points[0,0]", dot_u_points[0,0])
    print("dot_u_points[1,0]", dot_u_points[1,0])
    print("test[0,0]", test[0,0])
    print("test[1,0]", test[1,0])'''
    
    # calculate if point is in the box for all points simultaneously   
    uv_mask = np.logical_and(np.sign(dot_u_c1 - dot_u_points) * np.sign(dot_u_c2 - dot_u_points) <= 0,
                             np.sign(dot_v_c3 - dot_v_points) * np.sign(dot_v_c2 - dot_v_points) <= 0)
    
    
    complete_mask = np.logical_and(y_mask, uv_mask)
    
    #print("uv_mask.shape: ", uv_mask.shape)
    return complete_mask

def get_points_and_features_in_box_basecase(pred, corners, xyz, feat, verbose=False):
    count = 0
    number_of_boxes = corners.shape[0]
    number_of_points = xyz.shape[0]
    
    # test for every xyz point if it is in the box
    points_per_box = []
    features_per_box = []
    pred_filtered = []
    for i in range(number_of_boxes):
        points_and_features = []
        for j in range(number_of_points):
            # test if the point is in the box
            if inside_test(xyz[j], corners[i]):
                # if the point is in the box, add it to the list of points and features
                points_and_features.append((xyz[j], feat[j]))
                if(verbose):
                    print("point in box")
                
            else:
                if(verbose):
                    print("point not in box")
        # test if there is at least one point in the box
        if len(points_and_features) == 0:
            #print("No points in box")
            print("count: ", count)
            count = count + 1
            continue
        
        # if there are more than 512 points, randomly sample until 512
        if len(points_and_features) > 512:
            points_and_features = random.sample(points_and_features, 512)
        
        # if there are less than 512 points, randomly repeat points until 512
        else:
            while len(points_and_features) < 512:
                points_and_features.append(random.choice(points_and_features))
        
        # add the points and features to the list of points and features
        points, features = zip(*points_and_features)
        points_per_box.append(points)
        features_per_box.append(features)
        pred_filtered.append(pred[i])

        count = count + 1
    # convert the lists to numpy arrays
    pred_filtered = np.array(pred_filtered)
    points_per_box = np.array(points_per_box)
    features_per_box = np.array(features_per_box)
            
    return pred_filtered, points_per_box, features_per_box


def get_points_and_features_in_box_all(pred, corners, xyz, feat, verbose=False):
    mask = points_in_box_all_all(xyz, corners, verbose=verbose)
    # pred: (100, 7)
    xyz_feat = np.concatenate((xyz, feat), axis=1) #(16000, 3 + C)
    
    # test if there is at least one point in the box
    # (16000, 100, 3 + C)
    # mask: (16000, 100)
    
    # mask: (100, 16000)
    
    # xyz_feat: (100, 16000, 3 + C)
    # xyz_feat: (3 + C, 16000, 100)
    
    # (100, #points, 3 + C)
    
    # (100, 512, 3 + C)
    
    # (pred, xyz_feat) -> (100, 16000, 3 + C)
    
    # (100, 512, 3 + C)
    mask_transposed = np.transpose(mask) #(100, 16000)
    
    
    non_empty_boxes = np.any(mask_transposed, axis=1) #(100,)
    count_number_of_points_per_box = np.sum(mask_transposed, axis=1) #(100,)
    larger_than_512_mask = count_number_of_points_per_box > 512 #(100,)
    smaller_than_512_mask = count_number_of_points_per_box < 512 #(100,)
    
    # reperat xyz_feat for every box
    xyz_feat_repeated = np.tile(xyz_feat, (pred.shape[0], 1, 1)) #(100, 16000, 3 + C)
    print("xyz_feat_repeated.shape: ", xyz_feat_repeated.shape)

    # apply non_empty_boxes mask to xyz_feat_repeated to remove all boxes without points
    xyz_feat_filtered = xyz_feat_repeated[non_empty_boxes, :, :] 
    pred_filter = pred[non_empty_boxes, :] #(100, 7)
    print("pred_filter.shape: ", pred_filter.shape)
    print("non_empty_boxes.shape: ", non_empty_boxes.shape)
    
    # apply larger_than_512_mask to xyz_feat_filtered to get all boxes with more than 512 points
    xyz_feat_filtered_larger_than_512 = xyz_feat_filtered[larger_than_512_mask, :, :]
    pred_filtered_larger_than_512 = pred_filter[larger_than_512_mask, :]
    
    # randomly sample 512 points from every box (dim=0) of xyz_feat_filtered_larger_than_512 and put it in xyz_feat_filtered_larger_than_512 (dim=1,2)
    
    xyz_feat_filtered_larger_than_512 = xyz_feat_filtered_larger_than_512[:, ]
    
    # apply smaller_than_512_mask to xyz_feat_filtered to get all boxes with less than 512 points
    xyz_feat_filtered_smaller_than_512 = xyz_feat_filtered[smaller_than_512_mask, :, :]
    pred_filtered_smaller_than_512 = pred_filter[smaller_than_512_mask, :]
    
    
    
    

    
    return pred_filter,0,0

def get_points_and_features_in_box(pred, corners, xyz, feat, verbose=False):
    number_of_boxes = corners.shape[0]
    number_of_points = xyz.shape[0]
    
    # concatenate the xyz coordinates and the features
    xyz_feat = np.concatenate((xyz, feat), axis=1)
    
    # test for every xyz point if it is in the box
    points_per_box = []
    features_per_box = []
    pred_filtered = []
    for i in range(number_of_boxes):
        points_and_features = []
        '''for j in range(number_of_points):
            # test if the point is in the box
            if point_in_box(xyz[j], corners[i], verbose=verbose):
                # if the point is in the box, add it to the list of points and features
                points_and_features.append((xyz[j], feat[j]))
                if(verbose):
                    print("point in box")
        '''           
        mask = point_in_box_all(xyz, corners[i], verbose=verbose)
        xyz_feat_filtered = xyz_feat[mask]
                
        '''# test if there is at least one point in the box
        if len(points_and_features) == 0:
            continue
        
        # if there are more than 512 points, randomly sample until 512
        if len(points_and_features) > 512:
            points_and_features = random.sample(points_and_features, 512)
        
        # if there are less than 512 points, randomly repeat points until 512
        else:
            while len(points_and_features) < 512:
                points_and_features.append(random.choice(points_and_features))
        '''
        
        # test if there is at least one point in the box
        if xyz_feat_filtered.shape[0] == 0:
            continue
        
        # if there are more than 512 points, randomly sample until 512
        if xyz_feat_filtered.shape[0] > 512:
            xyz_feat_filtered = xyz_feat_filtered[np.random.choice(xyz_feat_filtered.shape[0], 512, replace=False)]
            
        # if there are less than 512 points, randomly repeat points until 512
        if xyz_feat_filtered.shape[0] < 512:
            # Calculate the number of points needed to reach 512
            points_needed = 512 - xyz_feat_filtered.shape[0]

            # Randomly sample a subset of the original array
            random_subset = np.random.choice(xyz_feat_filtered.shape[0], size=points_needed, replace=True)

            # Concatenate the original array with the randomly sampled subset
            xyz_feat_filtered = np.concatenate((xyz_feat_filtered, xyz_feat_filtered[random_subset]), axis=0)
            
            
        # add the points and features to the list of points and features
        #points, features = zip(*points_and_features)
        points = xyz_feat_filtered[:,0:4]
        features = xyz_feat_filtered[:,4:]
        
        points_per_box.append(points)
        features_per_box.append(features)
        pred_filtered.append(pred[i])

    # convert the lists to numpy arrays
    pred_filtered = np.array(pred_filtered)
    points_per_box = np.array(points_per_box)
    features_per_box = np.array(features_per_box)
            
    return pred_filtered, points_per_box, features_per_box
    

def roi_pool(pred, xyz, feat, config, verbose=False):
    '''
    Task 2
    a. Enlarge predicted 3D bounding boxes by delta=1.0 meters in all directions.
       As our inputs consist of coarse detection results from the stage-1 network,
       the second stage will benefit from the knowledge of surrounding points to
       better refine the initial prediction.
    b. Form ROI's by finding all points and their corresponding features that lie 
       in each enlarged bounding box. Each ROI should contain exactly 512 points.
       If there are more points within a bounding box, randomly sample until 512.
       If there are less points within a bounding box, randomly repeat points until
       512. If there are no points within a bounding box, the box should be discarded.
    input
        pred (N,7) bounding box labels
        xyz (N,3) point cloud
        feat (N,C) features
        config (dict) data config
    output
        valid_pred (K',7)
        pooled_xyz (K',M,3)
        pooled_feat (K',M,C)
            with K' indicating the number of valid bounding boxes that contain at least
            one point
    useful config hyperparameters
        config['delta'] extend the bounding box by delta on all sides (in meters)
        config['max_points'] number of points in the final sampled ROI
    '''
    
    # enlarge the bounding boxes
    enlarged_pred = enlarge_box(pred, config['delta'])
    
    # get the corners of the enlarged bounding boxes
    enlarged_pred_corners = label2corners(enlarged_pred) # ca 30 ms
    test = label2corners(pred)
    
    if(verbose):
        print("enlarged_pred_corners:")
        print(enlarged_pred_corners)
    
    # get the points in the enlarged bounding boxes TODO: do we need to change the xyz coordinates to the camera coordinate system?
    pred_filtered, points_in_enlarged_box, features_in_enlarged_box = get_points_and_features_in_box(pred, enlarged_pred_corners, xyz, feat, verbose=verbose)
    #_,_,_ = get_points_and_features_in_box_all(pred, enlarged_pred_corners, xyz, feat, verbose=verbose)
    
    print("pred_filtered.shape: ", pred_filtered.shape)
    return pred_filtered, points_in_enlarged_box, features_in_enlarged_box


if __name__ == '__main__':
    print("!---------------------------------------------------!")    
    print("!Tests run manually!")
    
    
    config = {'delta': 1.0, 'max_points': 512}
    feat = np.random.rand(100, 3)
    xyz = np.array([[1,0,1]])
    # (N,7) 3D bounding box with (x,y,z,h,w,l,ry)
    
    # create a list of xyz points with x between -3 and 3 with a step size of 0.1
    xyz_list = []
    for i in range(0, 61):
        xyz_list.append([0, 0, 0])
        #xyz_list.append([0, 0, i/10 - 3])
        #xyz_list.append([0, i/10 - 3, 0])
        
    xyz_list = np.array(xyz_list)

    pred = np.array([[0,0,0,1,1,1,0]]).astype(np.float32)
    pred_enlarged = enlarge_box(pred, delta=1.0)
    
    
    print("pred:") # y zwischen 0 und -1, x zwischen -0.5 und 0.5, z zwischen -0.5 und 0.5
    print(pred)
    print("pred corners:")
    print(label2corners(pred))
    
    print("pred_enlarged:") # y zwischen 1 und -2, x zwischen -1.5 und 1.5, z zwischen -1.5 und 1.5
    print(pred_enlarged)
    print("pred_enlarged corners:")
    print(label2corners(pred_enlarged))
    #gt = np.array([[0.5,0,0.5, 1, math.sqrt(2), math.sqrt(2), 0]])
    #pred = np.array([[0,0,0,1,1,1,0]])
    
    #print(get_iou(pred=pred, target=gt, verbose=True))
    #pred_filtered, points_in_elnarged_box, features_in_enlarged_box = roi_pool(pred, xyz_list, feat, config, verbose=True)
    #print("pred_filtered:")
    #print(pred_filtered)
