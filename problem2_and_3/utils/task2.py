import pickle

import numpy as np
import vispy

from task1 import label2corners
import random
from dvis import Visualizer


def enlarge_box(pred, delta=1.0):
    # copy to not change the original
    enlarged_pred = pred.copy()

    # enlarge the bounding box by delta on all sides (in meters)
    enlarged_pred[:, 3:6] += delta*2
    # change the center of the bounding box such that it is still in the middle of the bottom face of the enlarged box (+ since the y axis is inverted)
    enlarged_pred[:, 1] += delta

    return enlarged_pred


def point_in_box(point, corners, verbose=False):
    if (verbose):
        print("-------------------------------------")
        print("point: ", point)
    # if points is below the y value of the bottom face or above the y value of the top face -> return false
    if point[1] > corners[0][1] or point[1] < corners[4][1]:
        if (verbose):
            print("point is not in box because of y value")
        return False

    c1 = corners[1]
    c2 = corners[2]
    c3 = corners[3]

    u = c1 - c2
    v = c3 - c2

    if np.sign(np.dot(u, c1) - np.dot(u, point)) * np.sign(np.dot(u, c2) - np.dot(u, point)) > 0:
        if (verbose):
            print("point is not in box because of x value")
        return False

    if np.sign(np.dot(v, c3) - np.dot(v, point)) * np.sign(np.dot(v, c2) - np.dot(v, point)) > 0:
        if (verbose):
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

    return mask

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

def get_points_and_features_in_box(pred, corners, xyz, feat, verbose=False):
    number_of_boxes = corners.shape[0]

    # concatenate the xyz coordinates and the features
    xyz_feat = np.concatenate((xyz, feat), axis=1)
    
    # test for every xyz point if it is in the box
    points_per_box = []
    features_per_box = []
    pred_filtered = []

    for i in range(number_of_boxes):
        #mask = point_in_box_all_points(xyz, corners[i], verbose=verbose)
        mask = inside_test_fast(xyz, corners[i])
        xyz_feat_filtered = xyz_feat[mask]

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
    
    # get the points in the enlarged bounding boxes
    pred_filtered, points_in_enlarged_box, features_in_enlarged_box = get_points_and_features_in_box(pred, enlarged_pred_corners, xyz, feat, verbose=verbose)
    #pred_filtered, points_in_enlarged_box, features_in_enlarged_box = get_points_and_features_in_box_all(pred, enlarged_pred_corners, xyz, feat, verbose=verbose)

    return pred_filtered, points_in_enlarged_box, features_in_enlarged_box


if __name__ == '__main__':
    print("!---------------------------------------------------!")
    print("!Tests run manually!")

    # config = {'delta': 1.0, 'max_points': 512}
    # feat = np.random.rand(100, 3)
    # xyz = np.array([[1,0,1]])
    # # (N,7) 3D bounding box with (x,y,z,h,w,l,ry)
    #
    # # create a list of xyz points with x between -3 and 3 with a step size of 0.1
    # xyz_list = []
    # for i in range(0, 61):
    #     #xyz_list.append([i/10 - 3, 0, 0])
    #     #xyz_list.append([0, 0, i/10 - 3])
    #     xyz_list.append([0, i/10 - 3, 0])
    #
    # xyz_list = np.array(xyz_list)
    #
    # pred = np.array([[0,0,0,1,1,1,0]]).astype(np.float32)
    #
    # #gt = np.array([[0.5,0,0.5, 1, math.sqrt(2), math.sqrt(2), 0]])
    # #pred = np.array([[0,0,0,1,1,1,0]])
    #
    # #print(get_iou(pred=pred, target=gt, verbose=True))
    # pred_filtered, points_in_elnarged_box, features_in_enlarged_box = roi_pool(pred, xyz_list, feat, config, verbose=True)
    # print("pred_filtered:")
    # print(pred_filtered)

    file = open('tests/recordings/frame0', 'rb')

    # dump information to that file
    pred, xyz, features, config = pickle.load(file)
    print(config)
    # close the file
    file.close()
    visualizer = Visualizer()
    enlarged_pred = enlarge_box(pred, config['delta'])

    # get the corners of the enlarged bounding boxes
    enlarged_pred_corners = label2corners(enlarged_pred)
    one_large = np.array([enlarged_pred_corners[29, :, :]])
    one_pred = label2corners(np.array([pred[29, :]]))
    one_large1 = np.array([enlarged_pred_corners[52, :, :]])
    one_pred1 = label2corners(np.array([pred[52, :]]))
    one_large2 = np.array([enlarged_pred_corners[53, :, :]])
    one_pred2 = label2corners(np.array([pred[53, :]]))
    one_large3 = np.array([enlarged_pred_corners[61, :, :]])
    one_pred3 = label2corners(np.array([pred[61, :]]))
    one_large4 = np.array([enlarged_pred_corners[71, :, :]])
    one_pred4 = label2corners(np.array([pred[71, :]]))

    res = np.concatenate((one_pred, one_large, one_pred4, one_large4, one_pred3, one_large3, one_pred2, one_pred1,
                          one_large1, one_large2), axis=0)
    # valid_pred, points_in_enlarged_box, features_in_enlarged_box = roi_pool(pred=pred,xyz=xyz,feat=features,config=config)
    print("Calcuation done!!!!!!!")
    visualizer.update(xyz)
    visualizer.update_boxes(res)
    # visualizer.update_boxes(label2corners(pred))
    # visualizer.update(points_in_enlarged_box.reshape((-1, 3)))
    # visualizer.update_boxes(label2corners(valid_pred))
    vispy.app.run()
