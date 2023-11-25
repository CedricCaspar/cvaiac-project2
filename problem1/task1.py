import os
from load_data import load_data
from PIL import Image
import numpy as np

# Load data
data = load_data('data/demo.p') # Change to data.p for your final submission 

# extract everyting from the dictionary
img = data['image_2']
point_cloud = data['velodyne']
P_rect_20 = data['P_rect_20']
T_cam2_velo = data['T_cam2_velo']
sem_labels = data['sem_label']
color_map = data['color_map']

# Transform points to Cam 2 coordinates
point_cloud_cam2 = np.dot(T_cam2_velo, point_cloud[:, :4].T).T[:, :3]

# Filter out points behind the camera
valid_points_mask = point_cloud_cam2[:, 2] > 0
point_cloud_cam2 = point_cloud_cam2[valid_points_mask]
sem_labels = sem_labels[valid_points_mask]

# Apply intrinsic projection matrix to obtain 2d pixel coordinates
points_hom = np.hstack((point_cloud_cam2, np.ones((point_cloud_cam2.shape[0], 1))))
pixels = np.dot(P_rect_20, points_hom.T).T

# Normalize the pixel coordinates (remove homogeneous coordinate)
pixels = pixels[:, :2] / pixels[:, 2:]

# Round pixel coordinates to nearest integer
pixels = np.round(pixels).astype(int)

for i in range(pixels.shape[0]):
    x = pixels[i, 0]
    y = pixels[i, 1]
    if x >= 0 and x < img.shape[1] and y >= 0 and y < img.shape[0]:
        img[y, x, :] = color_map[sem_labels[i, 0]][::-1]
        # do a cross like shape for every point to make it more visible
        if(x-1 >= 0):
            img[y, x-1, :] = color_map[sem_labels[i, 0]][::-1]
        if(x+1 < img.shape[1]):
            img[y, x+1, :] = color_map[sem_labels[i, 0]][::-1]
        if(y-1 >= 0):   
            img[y-1, x, :] = color_map[sem_labels[i, 0]][::-1]
        if(y+1 < img.shape[0]):
            img[y+1, x, :] = color_map[sem_labels[i, 0]][::-1]
        

# Safe image
img = img.astype('uint8')  # Convert to uint8
im = Image.fromarray(img)
im.save("image_task1.jpeg")