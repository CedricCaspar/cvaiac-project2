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
    

def inside_test_fast(points, corners):
    t1,t2,t3,t4,b1,b2,b3,b4 = corners

    dir1 = (t3-b3)
    size1 = np.linalg.norm(dir1)
    dir1 = dir1 / size1

    #y_mask = np.logical_and(points[:,1] <= corners[0][1], points[:,1] >= corners[4][1])

    dir2 = (b2-b3) # z
    size2 = np.linalg.norm(dir2)
    dir2 = dir2 / size2

    dir3 = (b4-b3) # x 
    size3 = np.linalg.norm(dir3)
    dir3 = dir3 / size3

    cube3d_center = (b3 + t1)/2.0

    dir_vec = points - cube3d_center

    
    # project the points onto the three axes of the box
    dot_dir1 = np.dot(dir_vec, dir1)
    dot_dir2 = np.dot(dir_vec, dir2)
    dot_dir3 = np.dot(dir_vec, dir3)
    
    # convert the projected points from the interval 
    
    # create a mask for all points, true if the point is inside the box, false if not
    mask = np.logical_and(np.absolute(dot_dir1) * 2 <= size1,
                          np.logical_and(np.absolute(dot_dir2) * 2 <= size2,
                          np.absolute(dot_dir3) * 2 <= size3))
    
    indices = np.where(mask)[0]
    
    
    if indices.shape[0] == 0:
        return indices, 0, 0, 0, 0
    
    dot_dir1_inside = dot_dir1[indices]
    dot_dir2_inside = dot_dir2[indices]
    dot_dir3_inside = dot_dir3[indices]
    
    half_size1 = size1 / 2
    half_size2 = size2 / 2
    half_size3 = size3 / 2
    
    # convert the projected points from the interval [-size/2, size/2] to [0,6]
    dot_dir1_inside_projected = (dot_dir1_inside + half_size1) / size1 * 6
    dot_dir2_inside_projected = (dot_dir2_inside + half_size2) / size2 * 6
    dot_dir3_inside_projected = (dot_dir3_inside + half_size3) / size3 * 6
    
    # create indices between 0 and 6
    dot_dir1_inside_indices = np.floor(dot_dir1_inside_projected).astype(np.int32)
    dot_dir2_inside_indices = np.floor(dot_dir2_inside_projected).astype(np.int32)
    dot_dir3_inside_indices = np.floor(dot_dir3_inside_projected).astype(np.int32)
    
    # change all indices with 6 to 5
    dot_dir1_inside_indices[dot_dir1_inside_indices == 6] = 5
    dot_dir2_inside_indices[dot_dir2_inside_indices == 6] = 5
    dot_dir3_inside_indices[dot_dir3_inside_indices == 6] = 5
    
    #print("dot_dir1_inside_indices.shape: ", dot_dir1_inside_indices.shape)
    #print("dot_dir2_inside_indices.shape: ", dot_dir2_inside_indices.shape)
    #print("dot_dir3_inside_indices.shape: ", dot_dir3_inside_indices.shape)
    
    # combine them into one index
    dot_dir_inside_indices = dot_dir1_inside_indices * 36 + dot_dir2_inside_indices * 6 + dot_dir3_inside_indices
    #print("dot_dir_inside_indices.shape: ", dot_dir_inside_indices.shape)
    
    # calculate grid direction points
    dir3_dist_half_interval = size3 / 12
    dir1_dist_half_interval = size1 / 12
    dir2_dist_half_interval = size2 / 12
    
    scaling_array = np.array([[1,1,1],[3,3,3],[5,5,5],[7,7,7],[9,9,9],[11,11,11]])
    
                    
    grid_dir3 = dir3 * scaling_array * dir3_dist_half_interval
    grid_dir2 = dir2 * scaling_array * dir2_dist_half_interval
    grid_dir1 = dir1 * scaling_array * dir1_dist_half_interval

    return indices, dot_dir_inside_indices, grid_dir1, grid_dir2, grid_dir3


def get_points_and_features_in_box_final(pred, enlarged_pred, xyz, feat, max_points ,verbose=False):
    number_of_boxes = enlarged_pred.shape[0]

    #indices = []
    pred_filtered_indices = []
    features_per_box = []
    points_per_box = []
    
    max_points = max_points - 216

    for i in range(number_of_boxes): 
        
        base_vector = enlarged_pred[i][6]
        #print("base_vector.shape: ", base_vector.shape)
        # indices of points that are in box i (p,)
        ind, grid_indices, grid_dir1, grid_dir2, grid_dir3 = inside_test_fast(xyz, enlarged_pred[i]) 
        
        # number of points in box i (p)
        point_of_box_count = ind.shape[0]
        
        # if there are no points in the box, continue with the next box
        if point_of_box_count == 0:
            #print("no points in box ", i)
            continue
        
        final_grid_features = np.zeros((216, feat.shape[1]))
        #final_grid_points = np.zeros((216, 3))
        
        # calculate reverse index for grid points
        index1 = np.arange(216) // 36
        index2 = (np.arange(216) % 36) // 6
        index3 = (np.arange(216) % 36) % 6
        
        # calculate the grid points
        base_vector_reshaped = np.repeat(base_vector, 216, axis=0).reshape(216,3)
        final_grid_points = base_vector_reshaped + grid_dir1[index1] + grid_dir2[index2] + grid_dir3[index3]
        
        # get the features per grid index
        for j in range(216):
            
            # get the indices of the points that are in the grid
            indices_of_points_in_grid = np.where(grid_indices == j)[0]
            
            # if there are no points in the grid, continue with the next grid
            if indices_of_points_in_grid.shape[0] == 0:
                continue
            
            # get the actual indices of the features of the points in the grid
            actual_feature_indices = ind[indices_of_points_in_grid]
            
            # get the features of the points in the grid
            features_in_grid = feat[actual_feature_indices]
            
            # get the mean of the features in the grid
            mean_features_in_grid = np.mean(features_in_grid, axis=0)
            #print("mean_features_in_grid.shape: ", mean_features_in_grid.shape)
            
            # set the mean features of the grid
            final_grid_features[j] = mean_features_in_grid
              
        # if there are more than 512 points, randomly sample until 512
        if point_of_box_count > max_points:
            
            # sample 512 indices from 0 to point_of_box_count without replacement (512,) indices that are in the range of 0 to point_of_box_count
            #print("max_points: ", max_points)
            indices_of_indices=np.random.choice(point_of_box_count, max_points, replace=False)

            # get the actual indices of the points in the box by applying the sampled indices to the real indices array
            actual_indices = ind[indices_of_indices]

        # if there are less than 512 points, randomly repeat points until 512
        elif point_of_box_count < max_points:
            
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


        else:
            actual_indices = ind

        # concatenate grid and actual features and also grid points and actual points
        final_features = np.concatenate((final_grid_features, feat[actual_indices]), axis=0)
        final_points = np.concatenate((final_grid_points, xyz[actual_indices]), axis=0)

        #print("final_features.shape: ", final_features.shape)
        #print("final_points.shape: ", final_points.shape)

        # append, copy the features and points to the corresponding lists
        features_per_box.append(final_features)
        points_per_box.append(final_points)

        # append the pred index to the valid predictions list, since we have not skipped this box    
        pred_filtered_indices.append(i)

    # convert the lists to numpy arrays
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

    # config = {'delta': 1.0, 'max_points': 512}
    # xyz = np.array([[1,0,1]])
    # # (N,7) 3D bounding box with (x,y,z,h,w,l,ry)
    #
    # # create a list of xyz points with x between -3 and 3 with a step size of 0.1
    # xyz_list = []
    # xyz_list.append([0, 1, 0])
    # for i in range(0, 4):
    #     xyz_list.append([0, -i+3, i])
    #     #xyz_list.append([0, 0, i/10 - 3])
    #     #xyz_list.append([0, i/10 - 3, 0])
    #
    # xyz_list.append([0, 0, 0])
    # xyz_list = np.array(xyz_list)
    #
    # pred = np.array([[0,0,0,1,1,1,0], [1,0,0,2,1,1,0], [1000,1000,1000, 1,1,1,0] ,[0,0,0,1,1,1,np.pi/2], [1,0,0,2,1,1,np.pi/2]]).astype(np.float32)
    # pred_enlarged = enlarge_box(pred, delta=1.0)
    #
    # feat = np.random.rand(len(xyz_list), 3)
    # print("feat:")
    # print(feat[:6])
    #
    # print("pred_enlarged:") # y zwischen 1 und -2, x zwischen -1.5 und 1.5, z zwischen -1.5 und 1.5
    # print(pred_enlarged)
    #
    # print("xyz:") # y zwischen 1 und -2, x zwischen -1.5 und 1.5, z zwischen -1.5 und 1.5
    # print(xyz_list[:6])
    #
    # #transform_points_in_box_frame_mask(pred_enlarged, xyz_list)
    # a, b, c = roi_pool(pred, xyz_list, feat, config, verbose=True)
    #
    # print("-------------------------------------")
    # print("pred_filtered:")
    # print(a)
    # print("-------------------------------------")
    # print("points_in_enlarged_box:")
    # print(b)
    # print("-------------------------------------")
    # print("features_in_enlarged_box:")
    # print(c)


    #gt = np.array([[0.5,0,0.5, 1, math.sqrt(2), math.sqrt(2), 0]])
    #pred = np.array([[0,0,0,1,1,1,0]])
    
    #print(get_iou(pred=pred, target=gt, verbose=True))
    #pred_filtered, points_in_elnarged_box, features_in_enlarged_box = roi_pool(pred, xyz_list, feat, config, verbose=True)
    #print("pred_filtered:")
    #print(pred_filtered)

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
