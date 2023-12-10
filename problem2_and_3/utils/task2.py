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

def inside_test_other(points, label):
    # label = [x,y,z,h,w,l,ry]
    # translate the points to the origin
    # subtract the location of the box from the points
    translation = np.array([label[0], -label[1], label[2]])
    #test_label = label.copy()
    #test_label[1] = -test_label[1]
    points_origin = points - translation
    #points_origin[:,1] = points_origin[:,1] - label[3]/2
    #print("points_origin.shape: ", points_origin.shape)
    
    # rotate the points
    rot_y = -label[6]

    R_y = np.matrix([
            [np.cos(rot_y), 0, np.sin(rot_y)],
            [0, 1, 0],
            [-np.sin(rot_y), 0, np.cos(rot_y)]
        ])
    
    points_origin_rotated = np.dot(R_y, points_origin.T).T
    #print("points_origin_rotated.shape: ", points_origin_rotated.shape)
    #print("points_origin_rotated: ", points_origin_rotated)
    
    #x_mask = np.logical_and(points_origin_rotated[:,0] >= -label[5]/2, points_origin_rotated[:,0] <= label[5]/2)
    x_mask = (np.absolute(points_origin_rotated[:,0]) <= label[5]/2)
    #print("x_mask.shape: ", x_mask.shape)
    #print("x_mask: ", x_mask)
    #z_mask = np.logical_and(points_origin_rotated[:,2] >= -label[4]/2, points_origin_rotated[:,2] <= label[4]/2)
    z_mask = (np.absolute(points_origin_rotated[:,2]) <= label[4]/2)
    y_mask = np.logical_and(points_origin_rotated[:,1] >= 0, points_origin_rotated[:,1] <= label[3])
    #y_mask = np.logical_and(points_origin_rotated[:,1] >= -label[3]/2, points_origin_rotated[:,1] <= label[3]/2)
    #print("z_mask.shape: ", z_mask.shape)
    
    mask = np.ravel(np.logical_and(y_mask, np.logical_and(x_mask, z_mask)))
    #print("mask.shape: ", mask.shape)
    return mask
    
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
    t1,t2,t3,t4,b1,b2,b3,b4 = cube3d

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

    return True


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

def inside_test_fast_all(points, corners):
    t1 = corners[:,0]
    b2 = corners[:,5]
    b3 = corners[:,6]
    b4 = corners[:,7]
    
    y_mask = np.logical_and(points[:,1,np.newaxis] <= corners[:,0,1], points[:,1,np.newaxis] >= corners[:,4,1]).T

    dir2 = (b2-b3)
    size2 = np.linalg.norm(dir2,axis=1)[:,np.newaxis]
    dir2 = dir2 / size2

    dir3 = (b4-b3)
    size3 = np.linalg.norm(dir3,axis=1)[:,np.newaxis]
    dir3 = dir3 / size3

    cube3d_center = (b3 + t1)/2.0
    
    #calculate direction vector by subtracting the center of the box from the points
    dir_vec = points - cube3d_center[:,np.newaxis,:]

    abs_dot2 = np.absolute(np.einsum('npi,ni -> np',dir_vec, dir2))
    abs_dot3 = np.absolute(np.einsum('npi,ni -> np',dir_vec, dir3))

    mask = np.logical_and(y_mask,
                          np.logical_and(abs_dot2 * 2 <= size2,
                          abs_dot3 * 2 <= size3))
    return mask


def point_in_box_all_points(points, corners, verbose=False):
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

    # calculate if point is in the box for all points simultaneously
    uv_mask = np.logical_and(np.sign(dot_u_c1 - dot_u_points) * np.sign(dot_u_c2 - dot_u_points) <= 0, 
                                np.sign(dot_v_c3 - dot_v_points) * np.sign(dot_v_c2 - dot_v_points) <= 0)
    
    
    complete_mask = np.logical_and(y_mask, uv_mask)
          
    return complete_mask

def point_in_box_all_points_and_corners(points, corners_array, verbose=False):
    
    # calculate if point is below the y value of the bottom face or above the y value of the top face for all points and corners simultaneously
    y_mask = np.logical_and(points[:,1,np.newaxis] <= corners_array[:,0,1], points[:,1,np.newaxis] >= corners_array[:,4,1])
    
    c1 = corners_array[:,1]
    c2 = corners_array[:,2]
    c3 = corners_array[:,3]
    
    u = c1 - c2
    v = c3 - c2
    
    dot_u_c1 = np.einsum('ij,ij->i', c1, u) # c1: (100,3), u: (100,3) -> (100,)
    dot_u_c2 = np.einsum('ij,ij->i', c2, u)
    dot_v_c3 = np.einsum('ij,ij->i', c3, v)
    dot_v_c2 = np.einsum('ij,ij->i', c2, v)
    
    dot_u_points = np.einsum('ij,kj->ik', points, u) # u: (100,3), points: (16384,3) -> (16384,100)
    dot_v_points = np.einsum('ij,kj->ik', points, v)

    # calculate if point is in the box for all points simultaneously   
    uv_mask = np.logical_and(np.sign(dot_u_c1 - dot_u_points) * np.sign(dot_u_c2 - dot_u_points) <= 0,
                             np.sign(dot_v_c3 - dot_v_points) * np.sign(dot_v_c2 - dot_v_points) <= 0)
    
    complete_mask = np.logical_and(y_mask, uv_mask)
    
    return complete_mask


def get_points_and_features_in_box_all(pred, corners, xyz, feat, verbose=False):
    #mask = point_in_box_all_points_and_corners(xyz, corners, verbose=verbose)
    mask = inside_test_fast_all(xyz, corners)
    # TODO maybe implement this for faster code
    
    #xyz_feat = np.concatenate((xyz, feat), axis=1) #(16000, 3 + C)

    #mask_transposed = np.transpose(mask) #(100, 16000)
    
    non_empty_boxes = np.any(mask, axis=1) #(100,)
    
    pred_filtered = pred[non_empty_boxes] #(100, 7)

    return pred_filtered,0,0

def get_points_and_features_in_box(pred, corners, xyz, feat, max_points ,verbose=False):
    number_of_boxes = corners.shape[0]
    
    # concatenate the xyz coordinates and the features
    xyz_feat = np.concatenate((xyz, feat), axis=1)
    
    # test for every xyz point if it is in the box
    #points_per_box = np.zeros((number_of_boxes, 512, 3))
    #features_per_box = np.zeros((number_of_boxes, 512, feat.shape[1]))
    #pred_filtered = np.zeros((number_of_boxes, 7))
    
    points_per_box = []
    features_per_box = []
    pred_filtered = []
    #xyz_feat_final = np.zeros((512, 3 + feat.shape[1]))
    #xyz_feat_list = []
    
    #indices_no_points = []
    for i in range(number_of_boxes): 
        #mask = point_in_box_all_points(xyz, corners[i], verbose=verbose)
        mask = inside_test_fast(xyz, corners[i])
        xyz_feat_filtered = xyz_feat[mask]
        
        # test if there is at least one point in the box
        if xyz_feat_filtered.shape[0] == 0:
            #indices_no_points.append(i)
            continue
        
        # if there are more than 512 points, randomly sample until 512
        if xyz_feat_filtered.shape[0] > max_points:
            xyz_feat_filtered = xyz_feat_filtered[np.random.choice(xyz_feat_filtered.shape[0], max_points, replace=False)]
            #xyz_feat_final = xyz_feat_filtered[np.random.choice(xyz_feat_filtered.shape[0], 512, replace=False)]
            
        # if there are less than 512 points, randomly repeat points until 512
        if xyz_feat_filtered.shape[0] < max_points:
            # Calculate the number of points needed to reach 512
            points_needed = max_points - xyz_feat_filtered.shape[0]

            # Randomly sample a subset of the original array
            random_subset = np.random.choice(xyz_feat_filtered.shape[0], size=points_needed, replace=True)

            # Concatenate the original array with the randomly sampled subset
            xyz_feat_filtered = np.concatenate((xyz_feat_filtered, xyz_feat_filtered[random_subset]), axis=0)
            #xyz_feat_final[:xyz_feat_filtered.shape[0]] = xyz_feat_filtered
            #xyz_feat_final[xyz_feat_filtered.shape[0]:] = xyz_feat_filtered[random_subset]
            
            
        # add the points and features to the list of points and features
        points = xyz_feat_filtered[:, :3]
        features = xyz_feat_filtered[:, 3:]
        #points = xyz_feat_final[:, :3]
        #features = xyz_feat_final[:, 3:]
        
        #points_per_box[i] = points
        #features_per_box[i] = features
        #pred_filtered[i] = pred[i]
        
        points_per_box.append(points)
        features_per_box.append(features)
        pred_filtered.append(pred[i])
        #xyz_feat_list.append(xyz_feat_final)

    # convert the lists to numpy arrays
    pred_filtered = np.array(pred_filtered)
    points_per_box = np.array(points_per_box)
    features_per_box = np.array(features_per_box)
    
    #xyz_feat_final = np.array(xyz_feat_list)
    
    #points_per_box = xyz_feat_final[:, :, :3]
    #features_per_box = xyz_feat_final[:, :, 3:]
    
    
    #points_per_box = np.delete(points_per_box, indices_no_points, axis=0)
    #features_per_box = np.delete(features_per_box, indices_no_points, axis=0)
    #pred_filtered = np.delete(pred_filtered, indices_no_points, axis=0)
            
    return pred_filtered, points_per_box, features_per_box


def transform_points_in_box_frame_mask(pred, points):
    '''
    input
        pred (100, 7)
        points (16k, 3)
    '''
    N = len(pred)
    P = len(points)

    tiled_points = np.tile(points, (1, N)).reshape((-1, N, 3)) # (P, N, 3)

    #print("shape tiled: ", tiled_points[:5])
    center_shifted_points = tiled_points - pred[:, :3] # (P, N, 3)
    #print("shifted points: ", center_shifted_points[:5])

    n_cos = np.cos(-pred[:, 6])
    n_sin = np.sin(-pred[:, 6])
    rot_y = np.array([n_cos, np.zeros(N), -n_sin, np.zeros(N), np.ones(N), np.zeros(N), n_sin, np.zeros(N), n_cos]).T.reshape(N, 3, 3)
    #print(rot_y[:5])
    rot_points = np.einsum('pni,nji->pnj',center_shifted_points, rot_y)  # (P, N, 3) TODO isch rotation idi richtig richtig?
    #print(rot_points[:5])
    mask_y = np.logical_and(rot_points[:, :, 1:2] <= 0, rot_points[:, :, 1:2] >= -pred[np.newaxis, :, 3:4]) 

    mask_x = np.logical_and(rot_points[:, :, 0:1] >= -pred[np.newaxis, :, 4:5]/2, rot_points[:, :, 0:1] <= pred[np.newaxis, :, 4:5]/2) 

    mask_z = np.logical_and(rot_points[:, :, 2:3] >= -pred[np.newaxis, :, 5:6]/2, rot_points[:, :, 2:3] <= pred[np.newaxis, :, 5:6]/2) # TODO Stimmed die dimensione überi?
    #print(mask_x[:5])
    #print(mask_z[:5])
    return np.logical_and(np.logical_and(mask_x, mask_z), mask_y) # (P, N, bool)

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
