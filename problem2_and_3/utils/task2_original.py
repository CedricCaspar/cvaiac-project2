import numpy as np
#from .task1 import label2corners
import random


def label2corners(label):
    '''
    copied label2corners from task1.py in here such that no import is needed
    '''
    N = len(label)

    n_cos = np.cos(-label[:, 6])
    n_sin = np.sin(-label[:, 6])
    rot_y = np.array([n_cos, np.zeros(N), -n_sin, np.zeros(N), np.ones(N), np.zeros(N), n_sin, np.zeros(N), n_cos]).T.reshape(N, 3, 3)
    dimensions = np.array([label[:, 5], np.zeros(N), np.zeros(N), np.zeros(N), -label[:, 3], np.zeros(N), np.zeros(N), np.zeros(N), label[:, 4]]).T.reshape(N, 3, 3)

    rot_dimensions = np.einsum('nij,nkj->nik',dimensions, rot_y)

    half_dim = rot_dimensions / 2

    p0 = label[:, 0:3] + half_dim[:, 0] + half_dim[:, 2]
    p1 = label[:, 0:3] + half_dim[:, 0] - half_dim[:, 2]
    p2 = label[:, 0:3] - half_dim[:, 0] - half_dim[:, 2]
    p3 = label[:, 0:3] - half_dim[:, 0] + half_dim[:, 2]

    p4 = label[:, 0:3] + half_dim[:, 0] + half_dim[:, 2] + rot_dimensions[:, 1]
    p5 = label[:, 0:3] + half_dim[:, 0] - half_dim[:, 2] + rot_dimensions[:, 1]
    p6 = label[:, 0:3] - half_dim[:, 0] - half_dim[:, 2] + rot_dimensions[:, 1]
    p7 = label[:, 0:3] - half_dim[:, 0] + half_dim[:, 2] + rot_dimensions[:, 1]

    res = np.stack((p0, p1, p2, p3, p4, p5, p6, p7), axis=1)
    return res

def enlarge_box(pred, delta=1.0):
    #copy to not change the original
    enlarged_pred = pred.copy()
    
    # enlarge the bounding box by delta on all sides (in meters)
    enlarged_pred[:, 3:6] += delta*2 
    # change the center of the bounding box such that it is still in the middle of the bottom face of the enlarged box (+ since the y axis is inverted)
    enlarged_pred[:, 1] += delta
    
    return enlarged_pred
    

def inside_test_fast(points, corners):
    t1,t2,t3,t4,b1,b2,b3,b4 = corners

    dir1 = (t3-b3)
    size1 = np.linalg.norm(dir1)
    dir1 = dir1 / size1
    
    #y_mask = np.logical_and(points[:,1] <= corners[0][1], points[:,1] >= corners[4][1])

    dir2 = (b2-b3)
    size2 = np.linalg.norm(dir2)
    dir2 = dir2 / size2

    dir3 = (b4-b3)
    size3 = np.linalg.norm(dir3)
    dir3 = dir3 / size3

    cube3d_center = (b3 + t1)/2.0
    
    dir_vec = points - cube3d_center
    
    # create a mask for all points, true if the point is inside the box, false if not
    mask = np.logical_and(np.absolute(np.dot(dir_vec, dir1)) * 2 <= size1,
                          np.logical_and(np.absolute(np.dot(dir_vec, dir2)) * 2 <= size2,
                          np.absolute(np.dot(dir_vec, dir3)) * 2 <= size3))
    
    indices = np.where(mask)[0]

    return indices


def get_points_and_features_in_box_final(pred, enlarged_pred, xyz, feat, max_points ,verbose=False):
    number_of_boxes = enlarged_pred.shape[0]

    #indices = []
    pred_filtered_indices = []
    features_per_box = []
    points_per_box = []

    for i in range(number_of_boxes): 
        # indices of points that are in box i (p,)
        ind = inside_test_fast(xyz, enlarged_pred[i]) 
        
        # number of points in box i (p)
        point_of_box_count = ind.shape[0]
        
        # if there are no points in the box, continue with the next box
        if point_of_box_count == 0:
            #print("no points in box ", i)
            continue
        
        # if there are more than 512 points, randomly sample until 512
        if point_of_box_count > max_points:
            
            # sample 512 indices from 0 to point_of_box_count without replacement (512,) indices that are in the range of 0 to point_of_box_count
            indices_of_indices=np.random.choice(point_of_box_count, max_points, replace=False)
            
            # get the actual indices of the points in the box by applying the sampled indices to the real indices array
            actual_indices = ind[indices_of_indices]
            
            # append, copy the features and points to the corresponding lists
            features_per_box.append(feat[actual_indices])
            points_per_box.append(xyz[actual_indices])
            
        # if there are less than 512 points, randomly repeat points until 512
        if point_of_box_count < max_points:
            
            # Calculate the number of points needed to reach 512
            points_needed = max_points - point_of_box_count

            # Sample points_needed indices from 0 to point_of_box_count with replacement (because <512 we need replacement)
            # (points_needed,) indices that are in the range of 0 to point_of_box_count
            random_subset = np.random.choice(point_of_box_count, size=points_needed, replace=True)

            # create indices from 0 to point_box_count because we want to keep all original points that are already in the box
            a = np.arange(point_of_box_count)

            # concatenate the indices of the original points and the randomly sampled points
            indices_of_indices = np.concatenate((a, random_subset), axis=0)
            
            # get the actual indices of the points in the box by applying the sampled indices to the real indices array
            actual_indices = ind[indices_of_indices]
            
            # append, copy the features and points to the corresponding lists
            #print("actual_indices.shape: ", actual_indices.shape)
            features_per_box.append(feat[actual_indices])
            points_per_box.append(xyz[actual_indices])
        
        if point_of_box_count == max_points:
            # append, copy the features and points to the corresponding lists
            features_per_box.append(feat[ind])
            points_per_box.append(xyz[ind])
        
        # append the pred index to the valid predictions list, since we have not skipped this box    
        pred_filtered_indices.append(i)
    
    # convert the lists to numpy arrays
    #print("len(points_per_box): ", len(points_per_box))
    pred_filtered_indices = np.array(pred_filtered_indices)
    points_per_box_np = np.array(points_per_box)
    features_per_box_np = np.array(features_per_box)
    
    if pred_filtered_indices.shape[0] == 0:
        return np.array([]), np.array([]), np.array([])
    
    return pred[pred_filtered_indices], points_per_box_np, features_per_box_np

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
    
    # get the points in the enlarged bounding boxes
    pred_filtered, points_in_enlarged_box, features_in_enlarged_box = get_points_and_features_in_box_final(pred, enlarged_pred_corners, xyz, feat, config['max_points'], verbose=verbose)
    
    return pred_filtered, points_in_enlarged_box, features_in_enlarged_box


if __name__ == '__main__':
    print("!---------------------------------------------------!")    
    print("!Tests run manually!")
    
    np.set_printoptions(suppress = True)

    config = {'delta': 1.0, 'max_points': 512}
    xyz = np.array([[1,0,1]])
    # (N,7) 3D bounding box with (x,y,z,h,w,l,ry)
    
    # create a list of xyz points with x between -3 and 3 with a step size of 0.1
    xyz_list = []
    xyz_list.append([0, 1, 0])
    for i in range(0, 4):
        xyz_list.append([0, -i+3, i])
        #xyz_list.append([0, 0, i/10 - 3])
        #xyz_list.append([0, i/10 - 3, 0])
        
    xyz_list.append([0, 0, 0])
    xyz_list = np.array(xyz_list)

    pred = np.array([[0,0,0,1,1,1,0], [1,0,0,2,1,1,0], [1000,1000,1000, 1,1,1,0] ,[0,0,0,1,1,1,np.pi/2], [1,0,0,2,1,1,np.pi/2]]).astype(np.float32)
    pred_enlarged = enlarge_box(pred, delta=1.0)
    
    feat = np.random.rand(len(xyz_list), 3)
    print("feat:")
    print(feat[:6])
        
    print("pred_enlarged:") # y zwischen 1 und -2, x zwischen -1.5 und 1.5, z zwischen -1.5 und 1.5
    print(pred_enlarged)

    print("xyz:") # y zwischen 1 und -2, x zwischen -1.5 und 1.5, z zwischen -1.5 und 1.5
    print(xyz_list[:6])

    #transform_points_in_box_frame_mask(pred_enlarged, xyz_list)
    a, b, c = roi_pool(pred, xyz_list, feat, config, verbose=True)
    
    print("-------------------------------------")
    print("pred_filtered:")
    print(a)
    print("-------------------------------------")
    print("points_in_enlarged_box:")
    print(b)
    print("-------------------------------------")
    print("features_in_enlarged_box:")
    print(c)
    
    
    #gt = np.array([[0.5,0,0.5, 1, math.sqrt(2), math.sqrt(2), 0]])
    #pred = np.array([[0,0,0,1,1,1,0]])
    
    #print(get_iou(pred=pred, target=gt, verbose=True))
    #pred_filtered, points_in_elnarged_box, features_in_enlarged_box = roi_pool(pred, xyz_list, feat, config, verbose=True)
    #print("pred_filtered:")
    #print(pred_filtered)
