import random
import time
import PIL.Image as Image
import numpy as np
import igibson
import cv2
import os
import wandb
import argparse
import numpy as np
import yaml
import time
import pdb

import sys
sys.path.append('/home/user/data/vis_nav/flona')

from igibson.simulator import Simulator
from igibson.envs.igibson_env import iGibsonEnv
from igibson.render.profiler import Profiler
from igibson.utils.assets_utils import get_available_g_scenes
from igibson.robots import REGISTERED_ROBOTS
from igibson.utils.utils import let_user_pick
from igibson.render.mesh_renderer.mesh_renderer_settings import MeshRendererSettings
from igibson.render.mesh_renderer.mesh_renderer_cpu import MeshRenderer
from igibson.sensors.vision_sensor import VisionSensor
from igibson.utils.mesh_util import  quat2rotmat,xyzw2wxyz
from igibson.utils.transform_utils import axisangle2quat
from igibson.scenes.gibson_indoor_scene import StaticIndoorScene

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from torch.optim import Adam, AdamW
from torchvision import transforms
import torch.backends.cudnn as cudnn
from warmup_scheduler import GradualWarmupScheduler

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel

from model.data_utils import img_path_to_data, get_data_path, to_local_coords, resize_and_aspect_crop, img_path_to_data_and_point_transfer

"""
IMPORT YOUR MODEL HERE
"""
from model.flona import flona, DenseNetwork, PositionPredictionDenseNet
from model.flona_vint import flona_ViNT, replace_bn_with_gn
from diffusion_policy.diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D


from model.flona_dataset import flona_Dataset
from training.train_eval_loop import train_eval_loop_nomad, load_model

from training.train_utils import train_nomad, evaluate_nomad, execute_model
import matplotlib.pyplot as plt
import gc

import sys
sys.path.append('/home/user/data/vis_nav/flona')
sys.path.append("/home/user/data/vis_nav/f3loc")
from localization import *

IMG_RESIZE_SIZE = (96, 96)
IMAGE_ASPECT_RATIO = 1 / 1  # 4 / 3


def robot_execute_actions(env, robot, trajectory, current_position):
    '''
    let robot execute actions according to the given trajectory
    '''
    for subgoal in trajectory:
        sub_waywaypoints = sub_waypoints_generator(subgoal, current_position)  #generate four sub_waypoints for each next subgoal
        last_sub_waypoint = current_position
        for sub_waypoint in sub_waywaypoints:
            robot.set_position(sub_waypoint)
            ori = sub_waypoint - last_sub_waypoint
            angle = np.arctan2(ori[1], ori[0])
            ori_quat = axisangle2quat(np.array([0, 0, angle]))
            robot.set_orientation(ori_quat)
            env.step()
            last_sub_waypoint = sub_waypoint
            time.sleep(0.01)
        current_position = subgoal

def img_transform_f3(img):  # h, w, 3----np.array
    if img.shape[0] != 480 or img.shape[1] != 640:
        img = cv2.resize(img, (640, 480))
    # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img /= 255.0
    img -= np.array([0.485, 0.456, 0.406])
    img /= np.array([0.229, 0.224, 0.225])
    img = np.transpose(img, (2, 0, 1)) # 3, h, w
    img = np.expand_dims(img, axis=0)
    return img

def loc_f3(obss, poses, floor_plan, desdf, prior, mv_net, d_net, comp_net, device):
    """
    localization using f3loc
    """
    L = 3
    if len(obss) < L + 1:
        net_type = 'd'
    else:
        net_type = 'mvd'
    data_dict = {}
    
    imgs = np.concatenate([img_transform_f3(obs) for obs in obss[-L-1:]], axis=0).astype(np.float32)
    poses = np.stack(poses[-L-1:], axis=0).astype(np.float32)
    
    data_dict['imgs'] = imgs
    data_dict['poses'] = poses 
    data_dict['floorplan'] = floor_plan

    posterior, pose = localization_filter(net_type, device, data_dict, desdf, prior, mv_net, d_net, comp_net)
    
    return posterior, pose

def check_collision(pos, travers_map):
    """
    check if the position is in collision
    """
    # print(pos)
    pos_in_map = (pos * 100 + np.array([travers_map.shape[0], travers_map.shape[1]]) // 2).astype(np.int16)
    return travers_map[pos_in_map[1], pos_in_map[0]] == 0

def camera_set_and_record(env, current_position, current_heading):
    env.viewer.initial_pos = current_position
    env.viewer.initial_view_direction = current_heading - current_position # [0,0,0] will make the image black
    env.viewer.reset_viewer()
    env.renderer.set_camera(current_position, current_heading, [0, 0, 1])
    with Profiler("Render"):
        frame = env.renderer.render(modes=("rgb"))
    img = Image.fromarray((255 * np.concatenate(frame, axis=1)[:, :, :3]).astype(np.uint8))
    # plt.imshow(img)
    # plt.show()
    resized_img = resize_and_aspect_crop(img, IMG_RESIZE_SIZE, IMAGE_ASPECT_RATIO)
    env.step()
    return resized_img, np.array(img).astype(np.float32)
    
def camera_execute_actions(env, current_position, trajectory, cur_obs_list, context_size, travers_map, save_state, cur_img_list, cur_pos_yaw_list, floorplan, desdf, posterior, last_pos_yaw, mv_net, d_net, comp_net, device):
    '''
    let camera execute actions according to the given trajectory
    '''
    for subgoal in trajectory:
        sub_waypoints = sub_waypoints_generator(subgoal, current_position)  #generate four sub_waypoints for each next subgoal
        last_sub_waypoint = current_position
        for sub_waypoint in sub_waypoints:
            collision = check_collision(sub_waypoint[:2], travers_map)
                        
            # env.viewer.initial_pos = last_sub_waypoint
            # env.viewer.initial_view_direction = sub_waypoint - last_sub_waypoint # [0,0,0] will make the image black
            # env.viewer.reset_viewer()
            # current_position = last_sub_waypoint
            # current_heading_point = sub_waypoint
            
            # frame = env.renderer.render(modes=("rgb"))
            # img = Image.fromarray((255 * np.concatenate(frame, axis=1)[:, :, :3]).astype(np.uint8))
            # resized_img = resize_and_aspect_crop(img, IMG_RESIZE_SIZE, IMAGE_ASPECT_RATIO)
            
            # # env.renderer.set_camera(last_sub_waypoint, sub_waypoint, [0, 0, 1])
            # # env.renderer.render_ac
            # env.step()
            
            current_position = last_sub_waypoint
            current_heading_point = sub_waypoint
            resized_img, ori_img_arr = camera_set_and_record(env, current_position, current_heading_point)
            save_state.append(np.array([current_position[0], current_position[1], current_heading_point[0], current_heading_point[1], collision]))
            
            
            last_sub_waypoint = sub_waypoint
            time.sleep(0.01)
            
            if collision:
                print("collide")
                
                break
            
        if len(cur_obs_list) < context_size + 1:
            cur_obs_list.append(resized_img.unsqueeze(0))
        else:
            cur_obs_list.pop(0)
            cur_obs_list.append(resized_img.unsqueeze(0))
        if len(cur_pos_yaw_list) >= context_size + 1:
            cur_img_list.pop(0)
            cur_pos_yaw_list.pop(0)
        current_yaw = np.arctan2(current_heading_point[1] - current_position[1], current_heading_point[0] - current_position[0])
        cur_pos_yaw_list.append(np.array([current_position[0], current_position[1], current_yaw]))
        cur_img_list.append(ori_img_arr)
            
        if collision:
            current_yaw = np.arctan2(current_heading_point[1] - current_position[1], current_heading_point[0] - current_position[0])
            collision_num = 0
            while collision and collision_num < 8:
                collision_num += 1
                current_yaw += 45 / 180 * np.pi
                current_heading_point[:2] = current_position[:2] + np.array([np.cos(current_yaw), np.sin(current_yaw)]) * 0.02
                # env.viewer.initial_pos = current_position
                # env.viewer.initial_view_direction = current_heading_point - current_position # [0,0,0] will make the image black
                # env.viewer.reset_viewer()
                # frame = env.renderer.render(modes=("rgb"))
                # img = Image.fromarray((255 * np.concatenate(frame, axis=1)[:, :, :3]).astype(np.uint8))
                # resized_img = resize_and_aspect_crop(img, IMG_RESIZE_SIZE, IMAGE_ASPECT_RATIO)
                # env.step()
                resized_img, ori_img_arr = camera_set_and_record(env, current_position, current_heading_point)
                save_state.append(np.array([current_position[0], current_position[1], current_heading_point[0], current_heading_point[1], collision]))
                time.sleep(0.01)
                
                if len(cur_obs_list) < context_size + 1:
                    cur_obs_list.append(resized_img.unsqueeze(0))
                else:
                    cur_obs_list.pop(0)
                    cur_obs_list.append(resized_img.unsqueeze(0))
                if len(cur_pos_yaw_list) >= context_size + 1:
                    cur_img_list.pop(0)
                    cur_pos_yaw_list.pop(0)
                cur_pos_yaw_list.append(np.array([current_position[0], current_position[1], current_yaw]))
                cur_img_list.append(ori_img_arr)
                
                print('current_position:', current_position)
                print('current_heading_point:', current_heading_point)
                collision = check_collision(current_heading_point[:2], travers_map)
            break
    
    # f3loc
    
    if posterior is None or last_pos_yaw is None:
        prior = torch.tensor(np.ones_like(desdf["desdf"]) / desdf["desdf"].size, device=device).to(torch.float32)
    else:
        trans = get_rel_pose(torch.tensor(last_pos_yaw), torch.tensor(cur_pos_yaw_list[-1])).to(torch.float32).to(device)
        prior = transit(posterior, trans, sig_o=1.5, sig_x=0.1, sig_y=0.1, tsize=7, rsize=7)
    posterior, current_pos_yaw_f3 = loc_f3(cur_img_list, cur_pos_yaw_list, floorplan, desdf, prior, mv_net, d_net, comp_net, device)
    last_pos_yaw = cur_pos_yaw_list[-1]
    
    return current_position, current_heading_point, collision, posterior, current_pos_yaw_f3, last_pos_yaw

def camera_direct_execute_traj(env, current_position, trajectory, orientation, cur_obs_list, context_size):
    '''
    directly excute the trajectory
    '''
    for i in range(len(trajectory)):
        env.viewer.initial_pos = trajectory[i]
        env.viewer.initial_view_direction = orientation[i] - trajectory[i]
        env.viewer.reset_viewer()
        
        frame = env.renderer.render(modes=("rgb"))
        img = Image.fromarray((255 * np.concatenate(frame, axis=1)[:, :, :3]).astype(np.uint8))
        resized_img = resize_and_aspect_crop(img, (96,96), 4 / 3)
        if len(cur_obs_list) < context_size + 1:
            cur_obs_list.append(resized_img.unsqueeze(0))
        else:
            cur_obs_list.pop(0)
            cur_obs_list.append(resized_img.unsqueeze(0))
        
        env.step()
        time.sleep(0.01)
    return trajectory[-1], orientation[-1]

def choose_from_options(options, name, selection="user"):
    """
    Prints out options from a list, and returns the requested option.

    :param options: dict or Array, options to choose from. If dict, the value entries are assumed to be docstrings
        explaining the individual options
    :param name: str, name of the options
    :param random_selection: bool, if the selection is random (for automatic demo execution). Default False

    :return str: Requested option
    """
    # Select robot
    print("\nHere is a list of available {}s:\n".format(name))

    for k, option in enumerate(options):
        docstring = ": {}".format(options[option]) if isinstance(options, dict) else ""
        print("[{}] {}{}".format(k + 1, option, docstring))
    print()

    if not selection != "user":
        try:
            s = input("Choose a {} (enter a number from 1 to {}): ".format(name, len(options)))
            # parse input into a number within range
            k = min(max(int(s), 1), len(options)) - 1
        except:
            k = 0
            print("Input is not valid. Use {} by default.".format(list(options)[k]))
    else:
        k = random.choice(range(len(options)))

    # Return requested option
    return list(options)[k]

def get_first_options():
    return list(sorted(REGISTERED_ROBOTS.keys()))

def sub_waypoints_generator(subgoal, current_position):
    '''
    generate four sub_waypoints for each next subgoal
    '''
    sub_waypoints = []
    for i in range(5):
        sub_waypoints.append(current_position + (subgoal - current_position) * (i + 1) / 5)
    # sub_waypoints.append(subgoal)
    return sub_waypoints


if __name__ == "__main__":
    # load config file
    # torch.multiprocessing.set_start_method("spawn")
    config_path = '/home/user/data/vis_nav/flona/training/flona_eval.yaml'
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    print(config)
    
    # set random seed and some config supp
    if "seed" in config:
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        cudnn.deterministic = True
    if "clip_goals" not in config:
        config["clip_goals"] = False
    data_config = config["datasets"]
    if "eval_batch_size" not in config:
        config["eval_batch_size"] = config["batch_size"]
    
    # set device
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if "gpu_ids" not in config:
            config["gpu_ids"] = [0]
        elif type(config["gpu_ids"]) == int:
            config["gpu_ids"] = [config["gpu_ids"]]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
            [str(x) for x in config["gpu_ids"]]
        )
        print("Using cuda devices:", os.environ["CUDA_VISIBLE_DEVICES"])
    else:
        print("Using cpu")
    first_gpu_id = config["gpu_ids"][0]
    device = torch.device(
        f"cuda:{first_gpu_id}" if torch.cuda.is_available() else "cpu"
    )

    # set transform
    cudnn.benchmark = True  # good if input sizes don't vary
    transform = ([
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    transform = transforms.Compose(transform)
    
    
    # prepare for f3loc
    L = 3  # number of the source frames
    D = 128  # number of the depth planes
    d_min = 0.1  # minimum depth
    d_max = 15.0  # maximum depth
    d_hyp = -0.2  # depth transform (uniform sampling in d**d_hyp)
    F_W = 3 / 8  # camera intrinsic, focal length / image width
    orn_slice = 36  # number of discretized orientations
    trans_thresh = 0.005  # translation threshold (variance) if using comp_s
    net_type = 'mvd'
    device = 'cuda:0'
    log_dir = '/home/user/data/vis_nav/f3loc/log'
    
    # f3 models
    mv_net = None
    d_net = None
    comp_net = None
    mv_net = mv_depth_net_pl(D=D, d_min=d_min, d_max=d_max, d_hyp=d_hyp, shape_loss_weight=20, F_W=F_W)
    checkpoint = torch.load(os.path.join(log_dir, "mv_9_25.pth"))  
    mv_net.load_state_dict(checkpoint)
    mv_net = mv_net.to(device)
    # mv_net = mv_depth_net_pl.load_from_checkpoint(
    #     checkpoint_path=os.path.join(log_dir, "mv_9_25.pth"),
    #     D=D,
    #     d_min=d_min,
    #     d_max=d_max,
    #     d_hyp=d_hyp,
    # ).to(device)
    d_net = depth_net_pl.load_from_checkpoint(
        checkpoint_path=os.path.join(log_dir, "mono.ckpt"),
        d_min=d_min,
        d_max=d_max,
        d_hyp=d_hyp,
        D=D,
    ).to(device)
    if net_type == "comp":
        mv_net_pl = mv_depth_net_pl(D=D, d_hyp=d_hyp, F_W=F_W)
        mono_net_pl = depth_net_pl(d_min=d_min, d_max=d_max, d_hyp=d_hyp, D=D, F_W=F_W)
        comp_net = comp_d_net_pl.load_from_checkpoint(
            checkpoint_path=os.path.join(log_dir, "comp.ckpt"),
            mv_net=mv_net_pl.net,
            mono_net=mono_net_pl.encoder,
            L=L,
            d_min=d_min,
            d_max=d_max,
            d_hyp=d_hyp,
            D=D,
            F_W=F_W,
            use_pred=True,
        ).to(device)
        comp_net.eval()  # this is needed to disable batchnorm
    
        
    # Create the model
    vision_encoder = flona_ViNT(
        obs_encoding_size=config["encoding_size"],
        context_size=config["context_size"],
        mha_num_attention_heads=config["mha_num_attention_heads"],
        mha_num_attention_layers=config["mha_num_attention_layers"],
        mha_ff_dim_factor=config["mha_ff_dim_factor"],
    )
    vision_encoder = replace_bn_with_gn(vision_encoder)

    noise_pred_net = ConditionalUnet1D(
            input_dim=2,
            global_cond_dim=config["encoding_size"],#+ 6, # jinan
            down_dims=config["down_dims"],
            cond_predict_scale=config["cond_predict_scale"],
        )
    dist_pred_network = DenseNetwork(embedding_dim=config["encoding_size"])#+ 6)  #jinan
    # pos_ori_pred_network = PositionPredictionDenseNet(embedding_dim=config["encoding_size"])
    
    model = flona(
        vision_encoder=vision_encoder,
        noise_pred_net=noise_pred_net,
        dist_pred_net=dist_pred_network,
        # pos_ori_pred_net=pos_ori_pred_network
    )

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=config["num_diffusion_iters"],
        beta_schedule='squaredcos_cap_v2',
        clip_sample=True,
        prediction_type='epsilon'
    )
    
    
    # Model load 
    curr_dir = '/home/user/data/vis_nav/iGibson/igibson/examples/scripts'
    checkpoint_dir = '/home/user/data/vis_nav/flona/training/logs'
    load_flona_path = os.path.join(checkpoint_dir, "flona_4090", "flona_2024_08_09_22_27_50", "50.pth")
    load_ema_path = os.path.join(checkpoint_dir, "flona_4090", "flona_2024_08_09_22_27_50", "ema_50.pth")
    # load_flona_path = os.path.join(checkpoint_dir, "flona_jinan", "flona_2024_07_20_16_06_37", "latest.pth")
    # load_ema_path = os.path.join(checkpoint_dir, "flona_jinan", "flona_2024_07_20_16_06_37", "ema_72.pth")
    latest_flona_checkpoint = torch.load(load_flona_path, map_location ='cpu')
    latest_ema_checkpoint = torch.load(load_ema_path, map_location ='cpu')
    load_model(model, latest_flona_checkpoint)
    
    if len(config["gpu_ids"]) > 1:
        model = nn.DataParallel(model, device_ids=config["gpu_ids"])
    model = model.to(device)
    ema_model = EMAModel(model=model,power=0.75)
    load_model(ema_model.averaged_model, latest_ema_checkpoint)
    model.eval()
    
    
    # Simulator
    headless=False
    settings = MeshRendererSettings(enable_shadow=False, msaa=False)
    # s = Simulator(
    #     mode="gui_interactive" if not headless else "headless",
    #     image_width=512,
    #     image_height=512,
    #     rendering_settings=settings,
    #     device_idx=0
    # )
    # available_g_scenes = get_available_g_scenes()
    # scene_id = available_g_scenes[let_user_pick(available_g_scenes, selection=selection) - 1]
    
    # Parameters
    short_exec=True
    metric_waipoint_spacing = 0.045
    waypoint_spacing = 1
    max_steps = -1 if not short_exec else 90
    step = 0
    context_size = 3
    arrive_th = 0.3
    # test_scene_floors = ["Azusa_0", "Caruthers_0", "Dunmor_0", "Hainesburg_0", "Lathrup_0", "Samuels_0", "Spotswood_0", "Anaheim_0", "Ballou_0", "Connellsville_0", "Stilwell_0", "Andover_0", "Beach_0", "Cooperstown_0", "Elmira_0", "Hillsdale_0", "Maryhill_0", "Nimmons_0", "Rancocas_0", "Sasakwa_0", "Stokes_0", "Andover_1", "Bolton_0", "Hillsdale_1", "Matoaca_0", "Norvelt_0", "Reyno_0", "Sawpit_0", "Annawan_0", "Brentsville_0", "Dauberville_0", "Ewansville_0", "Hominy_0", "Swormville_0", "Applewold_1", "Brevort_0", "Dauberville_1", "Ewansville_1", "Hominy_1", "Mobridge_0", "Pablo_0", "Rockport_0", "Shingler_0", "Woonsocket_0", "Arkansaw_0", "Pettigrew_0", "Rosenberg_0", "Sisters_0", "Avonia_0", "Capistrano_1"]
    test_scene_floors = [ "Reyno_0", "Sawpit_0", "Annawan_0", "Brentsville_0", "Dauberville_0", "Ewansville_0", "Hominy_0", "Swormville_0", "Applewold_1", "Brevort_0", "Dauberville_1", "Ewansville_1", "Hominy_1", "Mobridge_0", "Pablo_0", "Rockport_0", "Shingler_0", "Woonsocket_0", "Arkansaw_0", "Pettigrew_0", "Rosenberg_0", "Sisters_0", "Avonia_0", "Capistrano_1"]

    # ["Azusa_0", "Caruthers_0", "Dunmor_0", "Hainesburg_0", "Lathrup_0"]
    # ["Azusa_0", "Caruthers_0", "Dunmor_0", "Hainesburg_0", "Lathrup_0", "Samuels_0", "Spotswood_0", "Anaheim_0", "Ballou_0", "Connellsville_0", "Stilwell_0", "Andover_0", "Beach_0", "Cooperstown_0", "Elmira_0", "Hillsdale_0", "Maryhill_0", "Nimmons_0", "Rancocas_0", "Sasakwa_0", "Stokes_0", "Andover_1", "Bolton_0", "Hillsdale_1", "Matoaca_0", "Norvelt_0", "Reyno_0", "Sawpit_0", "Annawan_0", "Brentsville_0", "Dauberville_0", "Ewansville_0", "Hominy_0", "Swormville_0", "Applewold_1", "Brevort_0", "Dauberville_1", "Ewansville_1", "Hominy_1", "Mobridge_0", "Pablo_0", "Rockport_0", "Shingler_0", "Woonsocket_0", "Arkansaw_0", "Pettigrew_0", "Rosenberg_0", "Sisters_0", "Avonia_0", "Capistrano_1"]
    state_save_dir = '/home/user/data/vis_nav/iGibson/igibson/examples/scripts/results/finetunedf3_flona/'
    if not os.path.exists(state_save_dir):
        os.makedirs(state_save_dir)
    img_save_dir = os.path.join(state_save_dir, 'img')
    if not os.path.exists(img_save_dir):
        os.makedirs(img_save_dir)
    state_save_dir = os.path.join(state_save_dir, 'trajectory')
    if not os.path.exists(state_save_dir):
        os.makedirs(state_save_dir)
    
    for scene_name_floor in test_scene_floors:
        print("scene_name_floor: ", scene_name_floor)
        scene_id = scene_name_floor.split('_')[0]
        floor = int(scene_name_floor.split('_')[1])
        # load scene
        s = Simulator(
            mode="gui_interactive" if not headless else "headless",
            image_width=512,
            image_height=512,
            rendering_settings=settings,
            device_idx=0
        )
        scene = StaticIndoorScene(
            scene_id,
            build_graph=True,
        )
        s.import_scene(scene)
        if not headless:
            s.viewer.initial_pos = [1.6, 0, 1.3]
            s.viewer.initial_view_direction = [-0.7, 0, -0.7]
            s.viewer.reset_viewer()
        # floorplan and travers map
        if floor == 0:
            floorplan_path = '/home/user/data/vis_nav/iGibson/igibson/dataset/trav_maps/' + scene_id + '/map.png'
            travers_path = '/home/user/data/vis_nav/iGibson/igibson/dataset/trav_maps/' + scene_id + '/floor_trav_test_0_modified_8bit.png'
        else:
            floorplan_path = '/home/user/data/vis_nav/iGibson/igibson/dataset/trav_maps/' + scene_name_floor + '/map.png'
            travers_path = '/home/user/data/vis_nav/iGibson/igibson/dataset/trav_maps/' + scene_name_floor + '/floor_trav_test_' + str(floor) + '_modified_8bit.png'
        floorplan = img_path_to_data(floorplan_path, (96,96))
        if floorplan.shape[0] > 3:
            floorplan = floorplan[:3]
        floorplan = floorplan.unsqueeze(0) # 1,h,w,3
        floorplan_ary = np.array(Image.open(floorplan_path).convert('RGBA') ) # original size
        travers_map = np.array(Image.open(travers_path)) # original size
        # load traj
        trajs_dir = '/home/user/data/vis_nav/iGibson/igibson/dataset/scenes_117/test/' + scene_id + '_' + str(floor)
        trajs_id = []
        for f in os.listdir(trajs_dir):
            if f.startswith('traj'):
                trajs_id.append(int(f.split('_')[1]))
        trajs_id.sort()
        # load desdf
        desdf_dir = scene_id
        if floor != 0:
            desdf_dir = scene_id + "_" + str(floor)
        desdf_file = os.path.join('/home/user/data/vis_nav/f3loc/data/desdf/', scene_name_floor, "desdf.npy")
        desdf = np.load(desdf_file, allow_pickle=True).item()
        
        # iterate trajs
        for i in range(10):
            traj_name = 'traj_' + str(trajs_id[i])
            traj_file = os.path.join('/home/user/data/vis_nav/iGibson/igibson/dataset/scenes_117/test/',f'{scene_id}_{floor}', traj_name, traj_name + '.npy')
    
            scene_dir = '/home/user/data/vis_nav/iGibson/igibson/data/g_dataset/' + scene_id
            with open(os.path.join(scene_dir, "floors.txt"), "r") as ff:  # floor z coordinate
                heights = sorted(list(map(float, ff.readlines())))
            base_height = heights[floor]
            height = 0.85 + base_height
            time.sleep(1)
            print("traj_name: ", traj_name)
            
            all_traj = np.load(traj_file)
            start_time = 4
            goal_time = -1
            # start to excute a first few positions--collect context
            trajectory_to_execute = []
            cur_obs_list = []
            cur_img_list = [] # for f3loc
            cur_pos_yaw_list = []
            trajectory_to_execute = [[all_traj[i][0], all_traj[i][1], height] for i in range(start_time - context_size, start_time + 1)]
            heading_to_execute = [[all_traj[i][2], all_traj[i][3], height] for i in range(start_time - context_size, start_time + 1)]
            for i in range(len(trajectory_to_execute)):
                trajectory_to_execute[i] = np.array(trajectory_to_execute[i])
                heading_to_execute[i] = np.array(heading_to_execute[i])
            goal_pos = np.array([[all_traj[goal_time][0], all_traj[goal_time][1]]])
            current_position, current_heading_point = camera_direct_execute_traj(s, trajectory_to_execute[0], trajectory_to_execute, heading_to_execute, cur_obs_list, context_size)
            
            
            
            save_num = 0
            save_state = []
            arrive = False
            collision_num = 0
            step = 0
            step += 1
            posterior = None
            last_pos_yaw = None
            current_pos_yaw_f3 = None
            floorplan_ary = np.array(Image.open(floorplan_path).convert('RGBA') )
            traj_img_save_dir = os.path.join(img_save_dir, scene_name_floor + '_' + traj_name)
            if not os.path.exists(traj_img_save_dir):
                os.makedirs(traj_img_save_dir)
            while step <= max_steps:
                with Profiler("Simulator step"):
                    if len(trajectory_to_execute) > 0:
                        # current_position, current_heading_point, collision = camera_execute_actions(s, current_position, trajectory_to_execute, cur_obs_list, context_size, travers_map, save_state)
                        current_position, current_heading_point, collision, posterior, current_pos_yaw_f3, last_pos_yaw = camera_execute_actions(s, current_position, trajectory_to_execute, cur_obs_list, context_size, travers_map, save_state, cur_img_list, cur_pos_yaw_list, floorplan, desdf, posterior, last_pos_yaw, mv_net, d_net, comp_net, device)
                        trajectory_to_execute = []
                    if collision:
                        print('into a stuck situation')
                        break
                    # if len(cur_obs_list) < context_size + 1:
                    #     cur_obs_list.append(resized_img.unsqueeze(0))
                    # else:
                    #     cur_obs_list.pop(0)
                    #     cur_obs_list.append(resized_img.unsqueeze(0))
                    if len(cur_obs_list) == context_size + 1:
                        cur_obs = torch.cat(cur_obs_list, dim=0)
                        cur_pos = np.array([current_position[:2]])
                        cur_heading = np.array([current_heading_point[:2]])
                        cur_heading = cur_pos + (cur_heading - cur_pos) / np.linalg.norm(cur_heading - cur_pos)
                        if np.linalg.norm(cur_pos - goal_pos) < arrive_th:
                            print("arrive at the target!")
                            arrive = True
                            break
                        
                        # if np.linalg.norm(cur_pos - temp_tar) < 0.3:   
                        #     actions_2d = execute_model(ema_model, cur_pos, cur_heading, goal_pos, cur_obs, floorplan, metric_waipoint_spacing, waypoint_spacing, transform, device, noise_scheduler, os.path.join(curr_dir, 'logs', f'{save_num}.png'))
                        #     temp_tar = np.expand_dims(actions_2d[-1], axis=0)     # totally believe the end of the action will be at the way to the goal
                        #     print('temp tar changed!')
                        # else:
                        #     actions_2d = execute_model(ema_model, cur_pos, cur_heading, temp_tar, cur_obs, floorplan, metric_waipoint_spacing, waypoint_spacing, transform, device, noise_scheduler, os.path.join(curr_dir, 'logs', f'{save_num}.png'))
                        
                        
                        current_pos_f3 = np.array([current_pos_yaw_f3[:2]])
                        current_pos_f3[0][0] = (current_pos_f3[0][0] - floorplan.shape[0] // 2) / 100
                        current_pos_f3[0][1] = (current_pos_f3[0][1] - floorplan.shape[1] // 2) / 100
                        current_heading_f3 = np.array([current_pos_f3[0] + [np.cos(current_pos_yaw_f3[2]), np.sin(current_pos_yaw_f3[2])]])
                        print('current_position:', current_position)
                        print('current_pos_f3:', current_pos_f3)
                        actions_2d = execute_model(ema_model, cur_pos, cur_heading, current_pos_f3, current_heading_f3, goal_pos, cur_obs, floorplan, metric_waipoint_spacing, waypoint_spacing, transform, device, noise_scheduler, floorplan_ary, os.path.join(traj_img_save_dir ,f'{save_num}.png')) # os.path.join(curr_dir, 'logs', f'{save_num}.png')
                        save_num += 1
                        for i in range(20):
                            action = actions_2d[i]
                            trajectory_to_execute.append(np.array([action[0], action[1], height]))
                    else:
                        frame = s.renderer.render(modes=("rgb"))
                        img = Image.fromarray((255 * np.concatenate(frame, axis=1)[:, :, :3]).astype(np.uint8))
                        resized_img = resize_and_aspect_crop(img, IMG_RESIZE_SIZE, IMAGE_ASPECT_RATIO)
                        cur_obs_list.append(resized_img.unsqueeze(0))
                    step += 1
            save_state = np.array(save_state)
            state_save_file = os.path.join(state_save_dir, scene_name_floor + '_' + traj_name + '.txt')
            np.savetxt(state_save_file, save_state, fmt='%f')
        s.disconnect()