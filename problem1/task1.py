#%%
import os
from load_data import load_data
from PIL import Image, ImageDraw
import numpy as np
import matplotlib.pyplot as plt

# Load data
data = load_data('data/demo.p') # Change to data.p for your final submission 

# extract everyting from the dictionary 
# TODO: using P_rect_00 and T_cam2_velo gives the same output as task description, but why?
# TODO: Why not use P_rect_20 and T_cam2_velo?
# Answer: The projections have the form P_rect_destinationFrame-originFrame and  T_destiantionFrame_originFrame. 
# da wir nur T_cam(?)_velo und P_rect_(?)0 haben muss von velo auf 0 projected werden und dann von 0 auf 2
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
        

# Drawing bounding boxes around cars
# 0. Get the 3d position of the corners for each bounding box:^(identical to 3dvis.py task) 


def project_3d_to_2d(points):
    points = points.reshape((-1,3))

    # Add a fourth coordinate with unit value to get homogenous coordinates
    points_hom = np.hstack((points, np.ones((points.shape[0], 1))))

    # # Velo coords to car2 cords
    points_hom = np.dot(data['T_cam2_velo'], points_hom.T).T

    #FIXME filter out points behind camera!

    # Apply intrinsic projection matrix to obtain 2d pixel coordinates (still homogenous)
    pixels = np.dot(data['P_rect_20'], points_hom.T).T

    # Normalize the pixel coordinates (remove homogeneous coordinate)
    pixels = pixels[:, :2] / pixels[:, 2:]

    print(pixels)
    # Round pixel coordinates to nearest integer
    pixels = np.round(pixels).astype(np.int32)

    return pixels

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

    dimensions = [dimensions[0]*np.array([0,0,1]), dimensions[1]*np.array([1,0,0]), dimensions[2]*np.array([0,1,0])]
    dimensions = np.dot(dimensions, R_z) # We rotate the cars
    
    p0 = location+dimensions[0]+dimensions[1]/2+dimensions[2]/2
    p1 = location+dimensions[0]-dimensions[1]/2+dimensions[2]/2
    p2 = location+dimensions[0]-dimensions[1]/2-dimensions[2]/2
    p3 = location+dimensions[0]+dimensions[1]/2-dimensions[2]/2

    p4 = location+dimensions[1]/2+dimensions[2]/2
    p5 = location-dimensions[1]/2+dimensions[2]/2
    p6 = location-dimensions[1]/2-dimensions[2]/2
    p7 = location+dimensions[1]/2-dimensions[2]/2

    print(p0)

    projected_corners = project_3d_to_2d(np.array([p0, p1, p2, p3, p4, p5, p6, p7]))

    corners.append(projected_corners)

img = img.astype('uint8')  # Convert to uint8
im = Image.fromarray(img)
draw = ImageDraw.Draw(im)



box_color = (0,255,0)
box_line_width = 4
for car in corners:
    draw.line([tuple(car[0]), tuple(car[1])], fill=box_color, width=box_line_width)
    draw.line([tuple(car[1]), tuple(car[2])], fill=box_color, width=box_line_width)
    draw.line([tuple(car[2]), tuple(car[3])], fill=box_color, width=box_line_width)
    draw.line([tuple(car[3]), tuple(car[0])], fill=box_color, width=box_line_width)

    draw.line([tuple(car[4]), tuple(car[5])], fill=box_color, width=box_line_width)
    draw.line([tuple(car[5]), tuple(car[6])], fill=box_color, width=box_line_width)
    draw.line([tuple(car[6]), tuple(car[7])], fill=box_color, width=box_line_width)
    draw.line([tuple(car[7]), tuple(car[4])], fill=box_color, width=box_line_width)

    draw.line([tuple(car[0]), tuple(car[4])], fill=box_color, width=box_line_width)
    draw.line([tuple(car[1]), tuple(car[5])], fill=box_color, width=box_line_width)
    draw.line([tuple(car[2]), tuple(car[6])], fill=box_color, width=box_line_width)
    draw.line([tuple(car[3]), tuple(car[7])], fill=box_color, width=box_line_width)


# Save image
im.show()
im.save("image_task1.jpeg")