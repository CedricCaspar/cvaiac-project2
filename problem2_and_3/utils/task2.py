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
    enlarged_pred[:,
    3:6] += delta * 2  # TODO: not sure if this is correct (this does increase the height by 2*delta only in 1 diretion)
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
        # print("np.sign(np.dot(u,c1) - np.dot(u, point)): ", np.sign(np.dot(u,c1) - np.dot(u, point)))
        # print("np.sign(np.dot(u,c2) - np.dot(u, point)): ", np.sign(np.dot(u,c2) - np.dot(u, point)))
        if (verbose):
            print("point is not in box because of x value")
        return False

    if np.sign(np.dot(v, c3) - np.dot(v, point)) * np.sign(np.dot(v, c2) - np.dot(v, point)) > 0:
        if (verbose):
            print("point is not in box because of z value")
        return False

    return True


def get_points_and_features_in_box(pred, corners, xyz, feat, verbose=False):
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
            if point_in_box(xyz[j], corners[i], verbose=verbose):
                # if the point is in the box, add it to the list of points and features
                points_and_features.append((xyz[j], feat[j]))
                if (verbose):
                    print("point in box")

        # test if there is at least one point in the box
        if len(points_and_features) == 0:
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
    enlarged_pred_corners = label2corners(enlarged_pred)
    if (verbose):
        print("enlarged_pred_corners:")
        print(enlarged_pred_corners)

    # get the points in the enlarged bounding boxes TODO: do we need to change the xyz coordinates to the camera coordinate system?
    pred_filtered, points_in_enlarged_box, features_in_enlarged_box = get_points_and_features_in_box(pred,
                                                                                                     enlarged_pred_corners,
                                                                                                     xyz, feat,
                                                                                                     verbose=verbose)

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

    valid_pred, points_in_enlarged_box, features_in_enlarged_box = roi_pool(pred=pred,
                                                                            xyz=xyz,
                                                                            feat=features,
                                                                            config=config)
    print("Calcuation done!!!!!!!")
    visualizer.update(points_in_enlarged_box.reshape((-1, 3)))
    visualizer.update_boxes(label2corners(valid_pred))
    vispy.app.run()
