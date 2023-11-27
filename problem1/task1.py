import os
from load_data import load_data
from PIL import Image, ImageDraw2
import numpy as np
import matplotlib.pyplot as plt
import cv2


def transform_points(data):
    
    # extract everyting needed from the dictionary
    img = data['image_2']
    point_cloud = data['velodyne']
    P_rect_20 = data['P_rect_20']
    T_cam0_velo = data['T_cam0_velo']
    sem_labels = data['sem_label']
    color_map = data['color_map']

    # Remove the fourth coordinate (reflectance value)
    point_cloud = point_cloud[:, :3]

    # Add a fourth coordinate with unit value to get homogenous coordinates
    point_cloud_hom = np.hstack((point_cloud, np.ones((point_cloud.shape[0], 1))))

    # Transform points to Cam 0 coordinates
    point_cloud_cam0 = np.dot(T_cam0_velo, point_cloud_hom.T).T

    # Filter out points behind the camera
    # this test works, because camera 0 and camera 2 are parallel
    valid_points_mask = point_cloud_cam0[:, 2] > 0
    point_cloud_cam0 = point_cloud_cam0[valid_points_mask]
    sem_labels = sem_labels[valid_points_mask]

    # Apply intrinsic projection matrix to obtain 2d pixel coordinates (still homogenous)
    pixels = np.dot(P_rect_20, point_cloud_cam0.T).T

    # Normalize the pixel coordinates (remove homogeneous coordinate)
    pixels = pixels[:, :2] / pixels[:, 2:]

    # Round pixel coordinates to nearest integer
    pixels = np.round(pixels).astype(np.int32)

    # loop over all projected points and color them in the image according to their semantic label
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
    
    return img

def draw_boxes(data):
    '''
          1 -------- 0
         /|         /|
        2 -------- 3 .
        | |        | |
        . 5 -------- 4
        |/    .    |/  here is the midde point
        6 -------- 7

    '''
    
    corners = []

    for car in data['objects']:
        height, width, length = car[8:11]
        location = np.array(car[11:14])
        rot_y = -car[14]
        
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
        
        # create homogenous coordinates
        points = np.hstack((points, np.ones((points.shape[0], 1))))
        
        # transform the points from cam0 to cam2
        points = np.dot(data['P_rect_20'], points.T).T
        
        # normalize the points (remove homogeneous coordinate)
        points = points[:, :2] / points[:, 2:]
        
        # round the points to the nearest integer
        points = np.floor(points).astype(np.int32)
        
        corners.append(points)
        
    return corners


# Load data
data = load_data('data/demo.p') # Change to data.p for your final submission 

# Transform points into image
img = transform_points(data)

# calculate the corners of the bounding box
corners = draw_boxes(data)

img = img.astype('uint8')  # Convert to uint8

img_opencv = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# draw lines between the corners
box_color = (0,255,0, 1)
box_line_width = 2
for car in corners:
    cv2.line(img_opencv, car[1], car[2], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[2], car[3], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[0], car[1], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[3], car[0], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[4], car[5], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[5], car[6], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[6], car[7], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[7], car[4], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[0], car[4], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[1], car[5], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[2], car[6], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[3], car[7], box_color, box_line_width, cv2.LINE_4)
    cv2.line(img_opencv, car[0], car[1], box_color, box_line_width, cv2.LINE_4)

# save image
cv2.imwrite("image_task1.png", img_opencv)
