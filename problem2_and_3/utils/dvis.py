# Computer Vision and Artificial Intelligence for Autonomous Cars
# Material for Problem 1 of Project 2
# For further questions contact Ozan Unal, ozan.unal@vision.ee.ethz.ch

import vispy
from vispy.scene import visuals, SceneCanvas
import numpy as np
import os
from load_data import load_data


class Visualizer():
    def __init__(self):
        self.canvas = SceneCanvas(keys='interactive', show=True, size=(2080, 1720))
        self.grid = self.canvas.central_widget.add_grid()
        self.view = vispy.scene.widgets.ViewBox(border_color='white',
                                                parent=self.canvas.scene)
        self.grid.add_widget(self.view, 0, 0)

        # Point Cloud Visualizer
        self.sem_vis = visuals.Markers()
        self.view.camera = vispy.scene.cameras.TurntableCamera(up='z', azimuth=90)
        self.view.add(self.sem_vis)
        visuals.XYZAxis(parent=self.view.scene)

        # Object Detection Visualizer
        self.obj_vis = visuals.Line()
        self.view.add(self.obj_vis)
        self.connect = np.asarray([[0, 1], [0, 3], [0, 4],
                                   [2, 1], [2, 3], [2, 6],
                                   [5, 1], [5, 4], [5, 6],
                                   [7, 3], [7, 4], [7, 6]])

    def update(self, points, color_array=[[230, 230, 230]]):
        '''
        :param points: point cloud data
                        shape (N, 3)          
        Task: Change this function such that each point
        is colored depending on its semantic label
        '''

        labelled_points = np.array([color_array[i % 512] for i, p in enumerate(points)])
        normalized_point = labelled_points / 255.
        # convert bgr to rgb
        normalized_point = normalized_point[:, ::-1]
        self.sem_vis.set_data(points, edge_color=normalized_point, face_color=normalized_point, size=2)

    def update_boxes(self, corners):
        '''
        :param corners: corners of the bounding boxes
                        shape (N, 8, 3) for N boxes
        (8, 3) array of vertices for the 3D box in
        following order:
            1 -------- 0
           /|         /|
          2 -------- 3 .
          | |        | |
          . 5 -------- 4
          |/         |/
          6 -------- 7
        If you plan to use a different order, you can
        change self.connect accordinly.
        '''
        for i in range(corners.shape[0]):
            connect = np.concatenate((connect, self.connect + 8 * i), axis=0) \
                if i > 0 else self.connect

        self.obj_vis.set_data(corners.reshape(-1, 3),
                              connect=connect,
                              width=2,
                              color=[0, 0.8, 0, 1])

    def filter_fov(self, data):
        velodyne_points = data['velodyne'][:, :3]
        T_cam0_velo = data['T_cam2_velo']
        P_rect_20 = data['P_rect_20']

        velodyne_points_hom = np.hstack((velodyne_points, np.ones((velodyne_points.shape[0], 1))))
        point_cloud_cam0 = np.dot(T_cam0_velo, velodyne_points_hom.T).T

        # Filter points behind camera
        valid_points_mask = point_cloud_cam0[:, 2] > 0
        point_cloud_cam0 = point_cloud_cam0[valid_points_mask]

        # apply filter to original velodyne points and semantic labels
        velodyne_points = velodyne_points[valid_points_mask]
        sem_labels = data['sem_label'][valid_points_mask]

        # Apply intrinsic projection matrix to obtain 2d pixel coordinates (still homogenous)
        pixels = np.dot(P_rect_20, point_cloud_cam0.T).T

        # Normalize the pixel coordinates (remove homogeneous coordinate)
        pixels = pixels[:, :2] / pixels[:, 2:]

        # Round pixel coordinates to nearest integer
        pixels = np.round(pixels).astype(np.int32)

        # Filter points outside of image
        img_height = data['image_2'].shape[0]
        img_width = data['image_2'].shape[1]

        # create mask for points inside image
        image_mask = (pixels[:, 0] >= 0) & (pixels[:, 0] < img_width) & (pixels[:, 1] >= 0) & (
                    pixels[:, 1] < img_height)

        # apply filter to original velodyne points and semantic labels and assing them to dictionary       
        data['velodyne'] = velodyne_points[image_mask]
        data['sem_label'] = sem_labels[image_mask]

        return data


if __name__ == '__main__':
    data = load_data('data/demo.p')  # Change to data.p for your final submission
    visualizer = Visualizer()

    # change this to True to filter all points in the cam2 fov
    filter = False
    if (filter):
        data = visualizer.filter_fov(data)

    visualizer.update(data['velodyne'][:, :3])
    '''
    Task: Compute all bounding box corners from given
    annotations. You can visualize the bounding boxes using
    visualizer.update_boxes(corners)
    '''
    # Only need dimensions, location and rotation_y
    # (N, 8, 3)
    corners = []
    for car in data["objects"]:
        dimensions = car[8:11]
        location = np.array(car[11:14])
        rot_y = car[14]

        R_z = np.matrix([
            [np.cos(rot_y), -np.sin(rot_y), 0],
            [np.sin(rot_y), np.cos(rot_y), 0],
            [0, 0, 1]
        ])

        location = np.array([car[13], -car[11], -car[12]])

        dimensions = [dimensions[0] * np.array([0, 0, 1]), dimensions[1] * np.array([1, 0, 0]),
                      dimensions[2] * np.array([0, 1, 0])]
        dimensions = np.dot(dimensions, R_z)  # We rotate the cars

        p0 = location + dimensions[0] + dimensions[1] / 2 + dimensions[2] / 2
        p1 = location + dimensions[0] - dimensions[1] / 2 + dimensions[2] / 2
        p2 = location + dimensions[0] - dimensions[1] / 2 - dimensions[2] / 2
        p3 = location + dimensions[0] + dimensions[1] / 2 - dimensions[2] / 2

        p4 = location + dimensions[1] / 2 + dimensions[2] / 2
        p5 = location - dimensions[1] / 2 + dimensions[2] / 2
        p6 = location - dimensions[1] / 2 - dimensions[2] / 2
        p7 = location + dimensions[1] / 2 - dimensions[2] / 2

        corners.append(np.array([p0, p1, p2, p3, p4, p5, p6, p7]))

    visualizer.update_boxes(np.array(corners))
    vispy.app.run()
