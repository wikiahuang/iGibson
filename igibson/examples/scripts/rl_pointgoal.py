import random
import time
import PIL.Image as Image
import numpy as np
import igibson
import cv2
import os
import argparse
import numpy as np
import yaml
import time
import pdb
import torchvision.transforms.functional as TF
import sys
sys.path.append('/home/user/data/vis_nav/flona')

from igibson.simulator import Simulator
from igibson.envs.igibson_env import iGibsonEnv
import matplotlib.gridspec as gridspec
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
from torchvision.transforms import ToPILImage
import torch
import torch.nn as nn
import diffusers
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from torch.optim import Adam, AdamW
from torchvision import transforms
import torch.backends.cudnn as cudnn
from warmup_scheduler import GradualWarmupScheduler
import networkx as nx   
import warnings
from matplotlib import MatplotlibDeprecationWarning

warnings.filterwarnings("ignore", category=MatplotlibDeprecationWarning)
from model.data_utils import img_path_to_data, get_data_path, to_local_coords, resize_and_aspect_crop, img_path_to_data_and_point_transfer
from igibson.examples.scripts.ppo_model import ppo
"""
IMPORT YOUR MODEL HERE
"""
import matplotlib.pyplot as plt
import gc

import sys

to_pil = ToPILImage()
IMG_RESIZE_SIZE = (192, 341)
IMAGE_ASPECT_RATIO = 1 / 1  # 4 / 3

def compute_relative_goal(goal, position, heading):
    goal_vec = goal - position
    # print("goal_vec: ", goal_vec)
    distance = np.linalg.norm(goal_vec)
    if distance == 0:
        return np.array([0.0, 0.0])

    goal_dir = goal_vec / distance
    heading_dir = (heading - position) / np.linalg.norm(heading - position)
    # print("heading_dir: ", heading_dir)
    dot = np.dot(heading_dir, goal_dir)
    det = heading_dir[0] * goal_dir[1] - heading_dir[1] * goal_dir[0]  # 2D cross product
    angle = np.arctan2(det, dot)

    return np.array([distance, angle])

def l2_distance(v1, v2):
    """Returns the L2 distance between vector v1 and v2."""
    return np.linalg.norm(np.array(v1) - np.array(v2))

def build_graph(floorplan_path):
    floorplan = np.array(Image.open(floorplan_path).convert('L'))    
    floorplan_size = int(floorplan.shape[0] / 10)
    floorplan = cv2.resize(floorplan, (floorplan_size, floorplan_size))
    floorplan = cv2.erode(floorplan, np.ones((3, 3)))
    floorplan[floorplan < 127] = 0
    floorplan[floorplan >= 127] = 255
    g = nx.Graph()
    for i in range(floorplan_size):
        for j in range(floorplan_size):
            if floorplan[i, j] == 0:
                continue
            g.add_node((i, j))
            # 8-connected graph
            neighbors = [(i - 1, j - 1), (i, j - 1), (i + 1, j - 1), (i - 1, j), (i + 1, j), (i - 1, j + 1), (i, j + 1), (i + 1, j + 1)] # modified
            for n in neighbors:
                if 0 <= n[0] < floorplan_size and 0 <= n[1] < floorplan_size and floorplan[n[0], n[1]] > 0:
                    # added
                    wgt = l2_distance(n, (i, j))
                    nneigh = [(n[0] - 1, n[1] - 1), (n[0], n[1] - 1), (n[0] + 1, n[1] - 1), (n[0] - 1, n[1])]
                    near_wall = False
                    for nn in nneigh:
                        if 0 <= nn[0] < floorplan_size and 0 <= nn[1] < floorplan_size and floorplan[nn[0], nn[1]] == 0:
                            near_wall = True
                            break
                    if near_wall:
                        wgt += 0.5
                    g.add_edge(n, (i, j), weight=wgt)
                    # g.add_edge(n, (i, j), weight=l2_distance(n, (i, j)))

    # only take the largest connected component
    largest_cc = max(nx.connected_components(g), key=len)
    g = g.subgraph(largest_cc).copy()
    floorplan[:, :] = 0
    for node in g.nodes:
        floorplan[node[0], node[1]] = 255
    return g, floorplan

def sub_waypoints_generator(subgoal, current_position):
    '''
    generate four sub_waypoints for each next subgoal
    '''
    sub_waypoints = []
    for i in range(25):
        sub_waypoints.append(current_position + (subgoal - current_position) * (i + 1) / 25)
    # sub_waypoints.append(subgoal)
    return sub_waypoints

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
        frame = env.renderer.render(modes=("3d"))
        depth = np.linalg.norm(frame[0][:, :, :3], axis=2)
        depth /= depth.max()
        frame[0][:, :, :3] = depth[..., None]  
        frames = cv2.cvtColor(np.concatenate(frame, axis=1), cv2.COLOR_RGB2BGR)
        frames = np.transpose(frames, (2, 0, 1))  # HWC to CHW
        frames = frames[0]*10
        img_tensor = torch.from_numpy(frames).unsqueeze(0).unsqueeze(0)
        resized = F.interpolate(img_tensor, size=(192, 341), mode='bilinear', align_corners=False)
        resized_img = resized.squeeze(0)

    env.step()
    return resized_img

def camera_direct_execute_traj(env, current_position, trajectory, orientation, cur_obs_list, context_size):
    '''
    directly excute the trajectory
    '''
    for i in range(len(trajectory)):
        env.viewer.initial_pos = trajectory[i]
        env.viewer.initial_view_direction = orientation[i] - trajectory[i]
        env.viewer.reset_viewer()
        
        frame = env.renderer.render(modes=("3d"))
        # print("frame shape:", frame[0].shape)   
        depth = np.linalg.norm(frame[0][:, :, :3], axis=2)
        depth /= depth.max()
        frame[0][:, :, :3] = depth[..., None]  
        frames = cv2.cvtColor(np.concatenate(frame, axis=1), cv2.COLOR_RGB2BGR)   
        #cv.mat to tensor
        frames = np.transpose(frames, (2, 0, 1))  # HWC to CHW
        frames = frames[0]*10
        img_tensor = torch.from_numpy(frames).unsqueeze(0).unsqueeze(0)
        resized = F.interpolate(img_tensor, size=(192, 341), mode='bilinear', align_corners=False)
        resized_img = resized.squeeze(0)

        if len(cur_obs_list) < context_size:
            cur_obs_list.append(resized_img.unsqueeze(0))
        else:
            cur_obs_list.pop(0)
            cur_obs_list.append(resized_img.unsqueeze(0))
        
        env.step()
        time.sleep(0.01)
    return trajectory[-1], orientation[-1]

def camera_execute_actions(env, current_position, current_heading_point, position_to_execute, heading_to_execute, cur_obs_list, context_size, travers_map, save_state):
    '''
    let camera execute actions according to the given trajectory
    '''
    print("length of position_to_execute:",len(position_to_execute))
    if len(position_to_execute) == 1:
        current_position = position_to_execute[0]
        current_heading_point = heading_to_execute[0]
        resized_img = camera_set_and_record(env, current_position, current_heading_point)
        save_state.append(np.array([current_position[0], current_position[1], current_heading_point[0], current_heading_point[1], False]))
        if len(cur_obs_list) < context_size:
            cur_obs_list.append(resized_img.unsqueeze(0))   
        else:
            cur_obs_list.pop(0)
            cur_obs_list.append(resized_img.unsqueeze(0))

        collision=False
    elif len(position_to_execute) > 1:
        current_yaw = np.arctan2(current_heading_point[1] - current_position[1], current_heading_point[0] - current_position[0])
        steps = len(position_to_execute)
        i = 0
        
        while i < steps:
            print("i:",i)
            collision = check_collision(position_to_execute[i][:2], travers_map)
            if collision:
                print(f"collide at {i}th step")
                print("position to execute:", position_to_execute)
                #adjust waypoints
                collision_num = 0
                while collision and collision_num <= 12:
                    collision_num += 1
                    new_yaws = [current_yaw + 15 * collision_num / 180 * np.pi, current_yaw - 15 * collision_num / 180 * np.pi]
                    for new_yaw in new_yaws:
                        new_heading_point = current_position[:2] + np.array([np.cos(new_yaw), np.sin(new_yaw)]) * 0.01
                        collision = check_collision(new_heading_point, travers_map)
                        if not collision:
                            current_heading_point[:2] = new_heading_point
                            print("new_heading_point:", new_heading_point)
                            break

                current_yaw = np.arctan2(current_heading_point[1] - current_position[1], current_heading_point[0] - current_position[0])
                for k in range(len(position_to_execute) - i):
                    position_to_execute[i + k][:2] = current_position[:2] + np.array([np.cos(current_yaw), np.sin(current_yaw)]) * 0.01 * k
                    heading_to_execute[i + k][:2] = current_position[:2] + np.array([np.cos(current_yaw), np.sin(current_yaw)]) * 0.01 * (k + 1)
                print("new position to execute:", position_to_execute)
            else:
                current_position = position_to_execute[i]
                current_heading_point = heading_to_execute[i]
                resized_img = camera_set_and_record(env, current_position, current_heading_point)
                save_state.append(np.array([current_position[0], current_position[1], current_heading_point[0], current_heading_point[1], collision]))
                i += 1
                if len(cur_obs_list) < context_size:
                    cur_obs_list.append(resized_img.unsqueeze(0))
                else:
                    cur_obs_list.pop(0)
                    cur_obs_list.append(resized_img.unsqueeze(0))

    return current_position, current_heading_point, collision

def action_to_pose(actions, cur_position, cur_heading, height):
    '''
    input: action, [0,1,2,3]
    output: global position and heading
    '''
    # print("cur_position: ", cur_position)  
    # print("cur_heading: ", cur_heading)
    positions = []
    headings = []
    height = np.array([height])
    if actions[0] == 0:
        #stop
        positions.append(np.concatenate((cur_position, height), axis=0))
        headings.append(np.concatenate((cur_heading, height), axis=0))    
    elif actions[0] == 1:
        #move forward 0.25m
        yaw = np.arctan2(cur_heading[1] - cur_position[1], cur_heading[0] - cur_position[0])
        subgoal = cur_position + np.array([np.cos(yaw), np.sin(yaw)]) * 0.25
        subwaypoints = sub_waypoints_generator(subgoal, cur_position)
        for subwaypoint in subwaypoints:
            positions.append(np.concatenate((subwaypoint, height), axis=0))
            headings.append(np.concatenate((subwaypoint + np.array([np.cos(yaw), np.sin(yaw)]) * 0.01, height), axis=0))
    elif actions[0] == 2:
        #turn left 30 degree
        # print("cur_heading.shape", 
        heading_vec = cur_heading - cur_position
        theta = np.deg2rad(30) 
        rot_matrix = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])
        new_heading_vec = rot_matrix @ heading_vec
        positions.append(np.concatenate((cur_position, height), axis=0))
        # headings.append((cur_position + np.array(np.cos(yaw), np.sin(yaw)) * 0.25).append(height))    
        headings.append(np.concatenate((cur_position + new_heading_vec, height), axis=0))
    elif actions[0] == 3:
        #turn right 30 degree
        heading_vec = cur_heading - cur_position
        theta = np.deg2rad(-30) 
        rot_matrix = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])
        new_heading_vec = rot_matrix @ heading_vec
        positions.append(np.concatenate((cur_position, height), axis=0))
        # headings.append((cur_position + np.array(np.cos(yaw), np.sin(yaw)) * 0.25).append(height))    
        headings.append(np.concatenate((cur_position + new_heading_vec, height), axis=0))     
    else:
        raise ValueError("actions should be in [0,1,2,3]")
    return positions, headings

if __name__=='__main__':

    config_path = '/home/user/data/vis_nav/iGibson/igibson/examples/scripts/config/test.yaml' 
    with open(config_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    torch.cuda.empty_cache()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")   
    cudnn.benchmark = True  # good if input sizes don't vary
    transform = ([
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    transform = transforms.Compose(transform)

    #1. load model 
    ppo_config = "/home/user/data/vis_nav/iGibson/igibson/examples/scripts/ppo_model/ddppo_pointnav.yaml"
    DDPPO = ppo.DDPPOTrainer(ppo_config, "eval", verbose=False)
    DDPPO._setup_actor_critic_agent()    
    checkpoint_path = "/home/user/data/vis_nav/iGibson/igibson/examples/scripts/ppo_model/rl_no_tune.pth"
    ckpt_dict = torch.load(checkpoint_path, map_location="cpu")
    # print("ckpt_dict", ckpt_dict.keys())
    DDPPO.agent.load_state_dict(ckpt_dict["state_dict"],strict=False)
    DDPPO.actor_critic = DDPPO.agent.actor_critic
    DDPPO.actor_critic.eval()
    DDPPO.actor_critic.to(device)
    # depth_generator = diffusers.MarigoldDepthPipeline.from_pretrained(
    #             "prs-eth/marigold-depth-lcm-v1-0", variant="fp16", torch_dtype=torch.float16
    #         ).to("cuda:0")
    #2. loop through the scenes
    scenes = config["test_scenes"]
    state_save_dir = config["state_save_dir"]
    if not os.path.exists(state_save_dir):
        os.makedirs(state_save_dir) 
    img_save_dir = os.path.join(state_save_dir, 'img_ppo_gt')
    if not os.path.exists(img_save_dir):
        os.makedirs(img_save_dir)
    traj_save_dir = os.path.join(state_save_dir, 'trajectory_ppo_gt')
    if not os.path.exists(traj_save_dir):
        os.makedirs(traj_save_dir)   
    headless = config["headless"]
    settings = MeshRendererSettings(enable_shadow=False, msaa=False)
    for scene in ["Andover_0"]:
        # if scene in ["Anaheim_0", "Andover_0", "Azusa_0", "Ballou_0", "Beach_0", "Caruthers_0", "Connellsville_0", "Dunmor_0", "Hainesburg_0", "Lathrup_0", "Samuels_0", "Spotswood_0", "Stilwell_0"]:
        #     continue
        # if scene == "Azusa_0":
        #     continue
        scene_id = scene.split('_')[0]
        floor = int(scene.split('_')[1]) 
        
        if floor == 0:
            foucused_map_path =  os.path.join(config["trav_maps_path"], scene_id, 'foucused_map.png')
        else:
            foucused_map_path =  os.path.join(config["trav_maps_path"], scene, 'foucused_map.png')
        g, floorplan = build_graph(foucused_map_path)
        

        #3. load scene in simulator
        s = Simulator(
            mode="gui_interactive" if not headless else "headless",
            image_width=512,
            image_height=512,
            rendering_settings=settings,
            device_idx=0
        )
        Scene = StaticIndoorScene(
            scene_id,
            build_graph=True,
        )
        s.import_scene(Scene)
        
        #4. set initial position and view direction
        if not headless:
            s.viewer.initial_pos =  config["initial_pos"]
            s.viewer.initial_view_direction = config["initial_view_direction"]
            s.viewer.reset_viewer()
            
        #5. get travers map
        if floor == 0:
            floorplan_path = config["trav_maps_path"] + scene_id + '/map.png'
            travers_path = config["trav_maps_path"] + scene_id + '/floor_trav_test_0_modified_8bit.png'
        else:
            floorplan_path = config["trav_maps_path"] + scene_id + '/map.png'
            travers_path = config["trav_maps_path"] + scene + '/floor_trav_test_' + str(floor) + '_modified_8bit.png'
        travers_map = np.array(Image.open(travers_path)) 
        floorplan_reiszed_path = config["traindataset"] + scene + '/floorplan.png'
        #6. get test trajs
        trajs_dir = config["testdataset"] + scene_id + '_' + str(floor)
        trajs_id = []
        for f in os.listdir(trajs_dir):
            if f.startswith('traj'):
                trajs_id.append(int(f.split('_')[1]))
        trajs_id.sort()
        #7. loop through the trajs
        for i in range(10):
            if i not in [8]:
                continue
            floorplan_ary = np.array(Image.open(floorplan_path).convert('RGBA') ) # original size
            traj_name = 'traj_' + str(trajs_id[i])
            traj_file = os.path.join(config["testdataset"],f'{scene_id}_{floor}', traj_name, traj_name + '.npy')   
            scene_dir = config["scene_path"] + scene_id
            with open(os.path.join(scene_dir, "floors.txt"), "r") as ff:  # floor z coordinate
                heights = sorted(list(map(float, ff.readlines())))
            base_height = heights[floor]
            height = 0.85 + base_height
            # time.sleep(2)
            all_traj = np.load(traj_file)
            start_time = 5
            goal_time = -1
            #a. start to excute a first few positions--collect context
            trajectory_to_execute = []
            cur_obs_list = []
            context_size = config["context_size"]
            trajectory_to_execute = [[all_traj[i][0], all_traj[i][1], height] for i in range(start_time - context_size, start_time )]
            heading_to_execute = [[all_traj[i][2], all_traj[i][3], height] for i in range(start_time - context_size, start_time )]
            for i in range(len(trajectory_to_execute)):
                trajectory_to_execute[i] = np.array(trajectory_to_execute[i])
                heading_to_execute[i] = np.array(heading_to_execute[i])
            goal_pos = np.array([[all_traj[goal_time][0], all_traj[goal_time][1]]])
            # goal_pos = np.array([[-2.8,-1.8]])
            current_position, current_heading_point = camera_direct_execute_traj(s, trajectory_to_execute[0], trajectory_to_execute, heading_to_execute, cur_obs_list, context_size)           
            for i in range(len(cur_obs_list)):
                cur_obs_list[i].to(device)
            # break 
            collision = False
            position_to_execute = [current_position]
            # print("type of position_to_execute: ", type(position_to_execute))
            heading_to_execute = [current_heading_point]

            test_recurrent_hidden_states = torch.zeros(
                DDPPO.actor_critic.net.num_recurrent_layers,
                DDPPO.config["NUM_PROCESSES"],
                512,
                device=device,
            )
            prev_actions = torch.zeros(
                DDPPO.config["NUM_PROCESSES"], 1, device=device, dtype=torch.long
            )
            not_done_masks = torch.zeros(DDPPO.config["NUM_PROCESSES"], 1, device=device)

            short_exec=True
            metric_waipoint_spacing = config["metric_waypoint_spacing"]
            waypoint_spacing = config["waypoint_spacing"]
            arrive_th = config["arrive_th"]
            max_steps = -1 if not short_exec else 90
            step = 0
            save_num = 0
            save_state = []
            arrive = False
            collision_num = 0
            step = 0
            step += 1
            traj_img_save_dir = os.path.join(img_save_dir, scene + '_' + traj_name)
            if not os.path.exists(traj_img_save_dir):
                os.makedirs(traj_img_save_dir)
            last_action = torch.tensor(0)
            while step <= max_steps:
                with Profiler("Simulator step"):                    
                    print('step: ', step)
                    if len(position_to_execute) > 0:
                        current_position, current_heading_point, collision = camera_execute_actions(s, current_position, current_heading_point, position_to_execute, heading_to_execute, cur_obs_list, context_size, travers_map, save_state)
                        print("====================================")
                        print("current_position: ", current_position)   
                        print("current_heading_point: ", current_heading_point) 
                        print("goal_pos: ", goal_pos)
                        # print("collision: ", collision) 
                        position_to_execute = []
                        heading_to_execute = []
                    if collision:
                        print('into a stuck situation')
                        break

                    if len(cur_obs_list) == context_size:
                        print("generate actions")   
                        # cur_obs = torch.cat(cur_obs_list, dim=0)
                        cur_obs = cur_obs_list[-1]
                        cur_pos = np.array(current_position[:2])
                        cur_heading = np.array(current_heading_point[:2])
                        cur_heading_normed = cur_pos + (cur_heading - cur_pos) / np.linalg.norm(cur_heading - cur_pos)
                        # print("current position: ", current_position)   
                        angle = np.random.uniform(-np.pi, np.pi)
                        noise_magintude = np.random.uniform(0,0.5)
                        noise = np.array([np.cos(angle), np.sin(angle)]) * noise_magintude  
                        # print("noise: ", noise)
                        cur_noisy_pos = cur_pos + noise
                        # print("current position after noise: ", cur_pos)
                        print("distance to goal: ", np.linalg.norm(cur_pos - goal_pos)) 
                        if np.linalg.norm(cur_pos - goal_pos) < arrive_th:
                            print(scene + '_' + traj_name + 'arrive the goal!!!')                                   
                            arrive = True
                            break
                        
                        # outputlist = depth_generator(cur_obs, output_latent=True)   
                        # depth = outputlist.prediction
                        #convert numpy to tensor
                        # depth = torch.tensor(depth*10).to(device)
                        
                        observations = {}
                        observations["rgb"] = cur_obs.to(device)
                        print("cur_obs shape: ", cur_obs.size())
                        observations["depth"] = cur_obs[:,0:1,:,:].permute(0,2,3,1).contiguous().to(device)
                        
                        gps = compute_relative_goal(goal_pos[0], cur_pos, cur_heading)
                        pointgoal_with_gps_compass = torch.tensor(
                            [[gps[0], gps[1]]], dtype=torch.float32
                        ).to(device)
                        observations["pointgoal_with_gps_compass"] = pointgoal_with_gps_compass
                        # print("pointgoal_with_gps_compass: ", pointgoal_with_gps_compass)
                        (_, actions, _, test_recurrent_hidden_states,) = DDPPO.actor_critic.act(
                            observations,
                            test_recurrent_hidden_states,
                            prev_actions,
                            not_done_masks,
                            deterministic=True,
                        )
                        prev_actions.copy_(actions)
                        if (actions==0).all():
                            print("actions: Stop")
                        elif (actions==1).all():
                            print("actions: forward")
                            step += 1
                        elif (actions==2).all():
                            if (last_action==3).all():
                                actions[0] = 1
                                print("actions: aforward")
                                step += 1
                            else:
                                print("actions: left")    
                        elif (actions==3).all():
                            if (last_action==2).all():
                                actions[0] = 1
                                print("actions: aforward")
                                step += 1
                            else:
                                print("actions: right")  
                        print("action:", actions)
                        last_action = actions
                        position_to_execute, heading_to_execute = action_to_pose(actions[0].cpu().numpy(), cur_pos, cur_heading, height)   
                        print("length of position_to_execute:", len(position_to_execute))
                        # print("heading_to_execute:", heading_to_execute)              
                        # actions_2d = execute_model(model, cur_obs, cur_pos, cur_heading, cur_heading_normed, cur_noisy_pos, goal_pos, shortest_actions,depth_latent, metric_waipoint_spacing, waypoint_spacing, device, noise_scheduler, floorplan_ary, floorplan_reiszed_path, os.path.join(traj_img_save_dir ,f'{save_num}.png')) # os.path.join(curr_dir, 'logs', f'{save_num}.png')
                        
                        positions_array = np.stack(position_to_execute, axis=0)
                        # print("positions_array: ", positions_array)
                        heading_array = np.stack(heading_to_execute, axis=0)
                        arr = heading_array -  positions_array
                        save_action = arr
                        gs = gridspec.GridSpec(6, 6)
                        gs.update(wspace = 0.9, hspace = 0.7)
                        ax1 = plt.subplot(gs[:2, :2])
                        ax2 = plt.subplot(gs[:2, 2:])
                        ax3 = plt.subplot(gs[2:, :3])
                        ax4 = plt.subplot(gs[2:, 3:])
                        
                        floor_width = floorplan_ary.shape[0]
                        # print("floor_width: ", floor_width)
                        end_xy = np.flip((np.array(goal_pos[0]) / 0.01 + floor_width / 2.0)).astype(int)
                        start_xy = np.flip((np.array(goal_pos[0]) / 0.01 + floor_width / 2.0)).astype(int)
                        floorplan_ary[
                            max(0, end_xy[0]-8) : min(end_xy[0]+8, floorplan_ary.shape[0]), 
                            max(0, end_xy[1]-8) : min(end_xy[1]+8, floorplan_ary.shape[1]), :] = np.array([0, 0, 255, 255])
                        
                        ax1.imshow(cur_obs[-1].permute(1,2,0).cpu().detach().numpy())
                        ax2.plot(save_action[:,0], save_action[:,1], marker = '.')
                        for i, xy in enumerate(positions_array):
                            xy = xy[:2] 
                            map_xy = np.flip((np.array(xy) / 0.01 + floor_width / 2.0)).astype(int)
                            # print("map_xy: ", map_xy)   
                            if i == 0:
                                start_xy = map_xy

                            color = np.array([255, 0, 0, 255])
                            # print("map_xy:", map_xy)
                            floorplan_ary[map_xy[0]-8 : map_xy[0]+8, map_xy[1]-8 : map_xy[1]+8, :] = color
                            
                            
                        ax3.imshow(floorplan_ary[max(0, start_xy[0]-200) : min(start_xy[0]+200, floorplan_ary.shape[0]), max(0, start_xy[1]-200) : min(start_xy[1]+200, floorplan_ary.shape[1]), :])
                        ax4.imshow(floorplan_ary)
                        # plt.plot(actions_meter_global[:,0], actions_meter_global[:,1], marker = 'o')
                        plt.savefig(os.path.join(traj_img_save_dir ,f'{save_num}.png'))
                        save_num += 1
                    else:
                        print("collect more context")
                        print(len(cur_obs_list))
                        frame = s.renderer.render(modes=("rgb"))
                        img = Image.fromarray((255 * np.concatenate(frame, axis=1)[:, :, :3]).astype(np.uint8))
                        resized_img = resize_and_aspect_crop(img, IMG_RESIZE_SIZE, IMAGE_ASPECT_RATIO)
                        cur_obs_list.append(resized_img.unsqueeze(0))
                    
            save_state = np.array(save_state)
            state_save_file = os.path.join(traj_save_dir, scene + '_' + traj_name + '.txt')
            np.savetxt(state_save_file, save_state, fmt='%f')

        s.disconnect()