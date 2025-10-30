import numpy as np
import sys
import cv2
sys.path.append('/mnt/data1/jiaxin/pyslam')
from config import Config

from visual_odometry import VisualOdometry
from camera  import PinholeCamera
from ground_truth import groundtruth_factory
from dataset import dataset_factory

#from mplot3d import Mplot3d
#from mplot2d import Mplot2d
from mplot_thread import Mplot2d, Mplot3d

from feature_tracker import feature_tracker_factory, FeatureTrackerTypes 
from feature_manager import feature_manager_factory
from feature_types import FeatureDetectorTypes, FeatureDescriptorTypes, FeatureInfo
from feature_matcher import feature_matcher_factory, FeatureMatcherTypes

from feature_tracker_configs import FeatureTrackerConfigs

config = Config()
cam = PinholeCamera(config.cam_settings['Camera.width'], config.cam_settings['Camera.height'],
                        config.cam_settings['Camera.fx'], config.cam_settings['Camera.fy'],
                        config.cam_settings['Camera.cx'], config.cam_settings['Camera.cy'],
                        config.DistCoef, config.cam_settings['Camera.fps'])
num_features=2000
tracker_config = FeatureTrackerConfigs.LK_SHI_TOMASI
tracker_config['num_features'] = num_features
feature_tracker = feature_tracker_factory(**tracker_config)
# print("feature_tracker!!!!!!!!!!!!!!!!!!!!!:", feature_tracker)
# cur_R = np.array([[-0.4848,0.8746,0],[0,0,-1],[-0.8746,-0.4848,0]])
# cur_t = np.array([0,-0.855,2.256])
# cur_R = np.array([[-0.707, 0, -0.707], [0.707, 0, -0.707], [0, -1, 0]])
# cur_t = np.array([0.707, -0.855, 2.121])
vo = VisualOdometry(cam, None, feature_tracker,None,None)
img_id = 0

def vo_reset(R, t):
    global img_id
    global feature_tracker
    img_id = 0
    vo = VisualOdometry(cam, None, feature_tracker, None, None)
    vo.cur_R = R
    vo.cur_t = t
    return vo

def vo_process(vo, img):
    global img_id
    img_id += 1
    if img is not None:
        # print("shape of img_np:", img.shape)
        vo.track(img, img_id) 
angle = np.arctan2(-1,-1)    
cur_R = np.array([[np.cos(angle), -np.sin(angle), 0], 
                    [ 0, 0, -1],
                    [np.sin(angle), np.cos(angle), 0]])
cur_t = np.array([[-2.16],[-1.16],[0]])       

img_path = "/home/user/data/vis_nav/iGibson/igibson/dataset/scenes_117/test/Azusa_0/traj_181/"
img1_path = "/home/user/data/vis_nav/iGibson/igibson/dataset/scenes_117/test/Azusa_0/traj_181/00005.png"
img2_path = "/home/user/data/vis_nav/iGibson/igibson/dataset/scenes_117/test/Azusa_0/traj_181/00006.png"
img3_path = "/home/user/data/vis_nav/iGibson/igibson/dataset/scenes_117/test/Azusa_0/traj_181/00010.png"
img4_path = "/home/user/data/vis_nav/iGibson/igibson/dataset/scenes_117/test/Azusa_0/traj_181/00014.png"
img5_path = "/home/user/data/vis_nav/iGibson/igibson/dataset/scenes_117/test/Azusa_0/traj_181/00020.png"
img6_path = "/home/user/data/vis_nav/iGibson/igibson/dataset/scenes_117/test/Azusa_0/traj_181/00026.png"
img_paths = []
for i in range(1,30):
    img = img_path + str(i).zfill(5) + ".png"
    print("img:", img)
    img_paths.append(img)  

img_id = 0
for idx, img in enumerate(img_paths):   
    if idx % 2 == 0:
        continue
    img1 = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
    img1 = cv2.resize(img1, (512, 512))
    vo_process(vo, img1)
    R1 =  np.transpose(cur_R).dot(vo.cur_R)
    t1 =  2 * np.transpose(cur_R).dot(vo.cur_t) + cur_t
    print("vo.cur_t:", vo.cur_t)
    print(R1)
    print(t1)  
    print(img_id)
