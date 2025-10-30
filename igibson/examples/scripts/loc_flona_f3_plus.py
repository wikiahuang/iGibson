import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
import torch
import numpy as np
from PIL import Image   
import time
import random
import cv2
import networkx as nx   
import math 
import yaml
import sys
import diffusers

from igibson.simulator import Simulator
from igibson.render.mesh_renderer.mesh_renderer_settings import MeshRendererSettings
from model.flona_plus import  flona
from model.deepfloor_net import deep_floor_net
from model.depth_latent_processor import depth_latent_processor, PositionalEncoding 
from model.rgb_processer import rgb_processer
from diffusion_policy.diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from igibson.scenes.gibson_indoor_scene import StaticIndoorScene
from igibson.render.profiler import Profiler
from model.data_utils import img_path_to_data, resize_and_aspect_crop
from training.train_utils import execute_model

sys.path.append('/home/user/data/vis_nav/flona')
sys.path.append("/home/user/data/vis_nav/f3loc")
from localization import *

IMG_RESIZE_SIZE = (96, 96)
IMAGE_ASPECT_RATIO = 1 / 1  # 4 / 3
# turn = False
def yaw_rotmat(yaw: float) -> np.ndarray:
    return np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
    )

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

def to_local_coords(            
    positions: np.ndarray, curr_pos: np.ndarray, curr_yaw
) -> np.ndarray:
    """
    Convert positions to local coordinates

    Args:
        positions (np.ndarray): positions to convert
        curr_pos (np.ndarray): current position
        curr_yaw (float): current yaw
    Returns:
        np.ndarray: positions in local coordinates
    """
    if len(curr_yaw) == 2:
        dir = curr_yaw - curr_pos
        #conver vector to yaw
        curr_yaw = np.arctan2(dir[1], dir[0])
    rotmat = yaw_rotmat(curr_yaw)
    if positions.shape[-1] == 2:
        rotmat = rotmat[:2, :2]
    elif positions.shape[-1] == 3:
        pass
    else:
        raise ValueError

    return (positions - curr_pos).dot(rotmat)

def compute_actions(traj_data, config):
    yaw = traj_data[:, 2:].copy()
    positions = traj_data[:, :2].copy()

    cur_pos = positions[0]
    cur_ori = yaw[0]
    cur_ori = cur_pos + (cur_ori - cur_pos) / np.linalg.norm(cur_ori - cur_pos)
    waypoints = to_local_coords(positions, positions[0], yaw[0])
    cur_pos_local = to_local_coords(cur_pos, positions[0], yaw[0])
    
    assert waypoints.shape == (32 , 2), f"{waypoints.shape} and {(48, 2)} should be equal"
    actions = waypoints    
    actions[:, :2] /= config["metric_waypoint_spacing"] * config["waypoint_spacing"]  # transform meters to waypoints(steps)
    cur_pos /= config["metric_waypoint_spacing"] * config["waypoint_spacing"]
    cur_ori /= config["metric_waypoint_spacing"] * config["waypoint_spacing"]
    return actions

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
        if len(cur_obs_list) < context_size:
            cur_obs_list.append(resized_img.unsqueeze(0))
        else:
            cur_obs_list.pop(0)
            cur_obs_list.append(resized_img.unsqueeze(0))
        
        env.step()
        time.sleep(0.01)
    return trajectory[-1], orientation[-1]

def camera_execute_actions(env, current_position, trajectory, cur_obs_list, context_size, travers_map, save_state, cur_img_list, cur_pos_yaw_list, floorplan, desdf, posterior, last_pos_yaw, mv_net, d_net, comp_net, device):
    '''
    let camera execute actions according to the given trajectory
    '''
    turn = False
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
            
        if len(cur_obs_list) < context_size:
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
            coin = np.random.rand() 
            if coin >= 0.5:
                while collision and collision_num < 8:
                    turn = True
                    print("turn right")
                    collision_num += 1
                    current_yaw -= 45 / 180 * np.pi
                    current_heading_point[:2] = current_position[:2] + np.array([np.cos(current_yaw), np.sin(current_yaw)]) * 0.02
                    
                    resized_img, ori_img_arr = camera_set_and_record(env, current_position, current_heading_point)
                    save_state.append(np.array([current_position[0], current_position[1], current_heading_point[0], current_heading_point[1], collision]))
                    time.sleep(0.01)
                    
                    # if len(cur_obs_list) < context_size:
                    #     cur_obs_list.append(resized_img.unsqueeze(0))
                    # else:
                    #     cur_obs_list.pop(0)
                    #     cur_obs_list.append(resized_img.unsqueeze(0))
                    for i in range(context_size):
                        cur_obs_list.pop(0)
                        cur_obs_list.append(resized_img.unsqueeze(0))
                    if len(cur_pos_yaw_list) >= context_size + 1:
                        cur_img_list.pop(0)
                        cur_pos_yaw_list.pop(0)
                    cur_pos_yaw_list.append(np.array([current_position[0], current_position[1], current_yaw]))
                    cur_img_list.append(ori_img_arr)
                    # print('current_position:', current_position)
                    # print('current_heading_point:', current_heading_point)
                    collision = check_collision(current_heading_point[:2], travers_map)
            else:
                while collision and collision_num < 8:
                    turn = True
                    print("turn left")
                    collision_num += 1
                    current_yaw += 45 / 180 * np.pi
                    current_heading_point[:2] = current_position[:2] + np.array([np.cos(current_yaw), np.sin(current_yaw)]) * 0.02
                    
                    resized_img, ori_img_arr = camera_set_and_record(env, current_position, current_heading_point)
                    save_state.append(np.array([current_position[0], current_position[1], current_heading_point[0], current_heading_point[1], collision]))
                    time.sleep(0.01)
                    
                    # if len(cur_obs_list) < context_size:
                    #     cur_obs_list.append(resized_img.unsqueeze(0))
                    # else:
                    #     cur_obs_list.pop(0)
                    #     cur_obs_list.append(resized_img.unsqueeze(0))
                    for i in range(context_size):
                        cur_obs_list.pop(0)
                        cur_obs_list.append(resized_img.unsqueeze(0))
                    if len(cur_pos_yaw_list) >= context_size + 1:
                        cur_img_list.pop(0)
                        cur_pos_yaw_list.pop(0)
                    cur_pos_yaw_list.append(np.array([current_position[0], current_position[1], current_yaw]))
                    cur_img_list.append(ori_img_arr)
                    # print('current_position:', current_position)
                    # print('current_heading_point:', current_heading_point)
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
    

    return current_position, current_heading_point, collision, turn, posterior, current_pos_yaw_f3, last_pos_yaw

def rotate_points_around_center(points, center, angle_rad):
    """
    points: (N, 2) array of 2D points
    center: (2,) array, the center of rotation
    angle_rad: rotation angle in radians
    """
    for i in range(len(points)):
        yaw = np.arctan2(points[i][1] - center[1], points[i][0] - center[0])
        new_yaw = yaw + angle_rad
        if i==0:
            print("current_position:",center )
            print("current_heading:",points[i])
            print("new_yaws:",new_yaw)
        distance = np.linalg.norm(points[i][:2] - center)
        points[i][:2] = center + np.array([np.cos(new_yaw), np.sin(new_yaw)]) * distance
    return points

def camera_execute_actions_turn(env, current_position, current_heading_point, trajectory, cur_obs_list, context_size, travers_map, save_state):
    '''
    let camera execute actions according to the given trajectory
    '''
    skip = False
    steps = len(trajectory)
    i = 0
    current_yaw = np.arctan2(current_heading_point[1] - current_position[1], current_heading_point[0] - current_position[0])
    while i < steps:
        print("i:",i)
        collision = check_collision(trajectory[i][:2], travers_map)
        if not collision:
            sub_waypoints = sub_waypoints_generator(trajectory[i], current_position)
            last_sub_waypoint = current_position
            for sub_waypoint in sub_waypoints:
                current_position = last_sub_waypoint
                current_heading_point = sub_waypoint
                current_yaw = np.arctan2(current_heading_point[1] - current_position[1], current_heading_point[0] - current_position[0])
                resized_img = camera_set_and_record(env, current_position, current_heading_point)
                save_state.append(np.array([current_position[0], current_position[1], current_heading_point[0], current_heading_point[1], collision]))
                last_sub_waypoint = sub_waypoint
                if len(cur_obs_list) < context_size:
                    cur_obs_list.append(resized_img.unsqueeze(0))
                else:
                    cur_obs_list.pop(0)
                    cur_obs_list.append(resized_img.unsqueeze(0))
            # current_position = last_sub_waypoint
            # current_heading_point[:2] = current_position[:2] + np.array([np.cos(current_yaw), np.sin(current_yaw)]) * 0.01
            # time.sleep(0.5)
            print("steping")
            i += 1
        else:
            print("collide")
            print("current position:",current_position)
            current_heading_point = trajectory[i].copy()
            current_yaw = np.arctan2(current_heading_point[1] - current_position[1], current_heading_point[0] - current_position[0])
            collision_num = 0
            while collision and collision_num <= 12:
                collision_num += 1
                print("collision_num:",collision_num)
                new_yaws = [current_yaw + 15 * collision_num / 180 * np.pi, current_yaw - 15 * collision_num / 180 * np.pi]
                distance = np.linalg.norm(current_heading_point[:2] - current_position[:2])
                print("distance:",distance)
                for new_yaw in new_yaws:

                    new_heading_point = current_position[:2] + np.array([np.cos(new_yaw), np.sin(new_yaw)]) * distance
                    collision = check_collision(new_heading_point, travers_map)
                    if collision:
                        print("current heading point:", new_heading_point)
                    if not collision:
                        current_heading_point[:2] = new_heading_point
                        delta_yaw = new_yaw - current_yaw
    
                        future_points = trajectory[i:]
                        rotated_points = rotate_points_around_center(future_points, current_position[:2], delta_yaw)

                        for j, point in enumerate(rotated_points, start=i):
                            trajectory[j] = point                        
                        break
            if collision and collision_num > 12:
                skip = True
                break

    return current_position, current_heading_point, collision, skip

    

def sub_waypoints_generator(subgoal, current_position):
    '''
    generate four sub_waypoints for each next subgoal
    '''
    sub_waypoints = []
    for i in range(5):
        sub_waypoints.append(current_position + (subgoal - current_position) * (i + 1) / 5)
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
        frame = env.renderer.render(modes=("rgb"))
    img = Image.fromarray((255 * np.concatenate(frame, axis=1)[:, :, :3]).astype(np.uint8))
    
    resized_img = resize_and_aspect_crop(img, IMG_RESIZE_SIZE, IMAGE_ASPECT_RATIO)
    env.step()
    return resized_img, np.array(img).astype(np.float32)

def load_model(checkpoint_path, config):  
    deepfloor_net = deep_floor_net(
        floorplan_encoder=config["floorplan_encoder"],
        floorplan_encoding_size=config["encoding_size"],
    )  
    depth_processor = depth_latent_processor(
        depth_encoding_size=config["encoding_size"],
        context_size=config["context_size"],
        mha_num_attention_heads=config["mha_num_attention_heads"],
        mha_num_attention_layers=config["mha_num_attention_layers"],
        mha_ff_dim_factor=config["mha_ff_dim_factor"],
    )
    # rgbprocesser = rgb_processer(
    #     context_size=config["context_size"],
    #     rgb_encoding_size=config["encoding_size"],
    #     mha_num_attention_heads=config["mha_num_attention_heads"],
    #     mha_num_attention_layers=config["mha_num_attention_layers"],
    #     mha_ff_dim_factor=config["mha_ff_dim_factor"],
    # )
    noise_pred_net = ConditionalUnet1D(
            input_dim=2,
            local_cond_dim=2,
            global_cond_dim=config["encoding_size"],    # +6
            down_dims=config["down_dims"],
            cond_predict_scale=config["cond_predict_scale"],
        )   
    model = flona(
        depth_latent_processor=depth_processor,
        noise_pred_net=noise_pred_net,
        deep_floor_net=deepfloor_net,
    ) 
    print("checkpoint_path:", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cuda:0') 
    checkpoint = {k.replace('module.', ''): v for k, v in checkpoint.items()} 
    model.load_state_dict(checkpoint, strict=True) 
    model.eval()    
    model.to('cuda:0')
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=config["num_diffusion_iters"],
        beta_schedule='squaredcos_cap_v2',
        clip_sample=True,
        prediction_type='epsilon'
    )    
    return model, noise_scheduler

def execute_navigation_task(checkpoint_path, config):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")   
    #1. load model
    model, noise_scheduler = load_model(checkpoint_path, config)
       
    depth_generator = diffusers.MarigoldDepthPipeline.from_pretrained(
                "prs-eth/marigold-depth-lcm-v1-0", variant="fp16", torch_dtype=torch.float16
            ).to("cuda:0")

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


    #2. loop through the scenes
    scenes = config["test_scenes"]
    state_save_dir = config["state_save_dir"]
    if not os.path.exists(state_save_dir):
        os.makedirs(state_save_dir) 
    img_save_dir = os.path.join(state_save_dir, 'img_f3')
    if not os.path.exists(img_save_dir):
        os.makedirs(img_save_dir)
    traj_save_dir = os.path.join(state_save_dir, 'trajectory_f3')
    if not os.path.exists(traj_save_dir):
        os.makedirs(traj_save_dir)   
    headless = config["headless"]
    settings = MeshRendererSettings(enable_shadow=False, msaa=False)
    scene_num = -1
    for scene in scenes:
        if scene in ["Azusa_0", "Caruthers_0", "Dunmor_0", "Hainesburg_0", "Lathrup_0", "Samuels_0", "Spotswood_0", "Anaheim_0", "Ballou_0", "Connellsville_0", "Stilwell_0", "Andover_0", "Beach_0", "Cooperstown_0", "Elmira_0", "Hillsdale_0", "Maryhill_0", "Nimmons_0", "Rancocas_0", "Sasakwa_0","Stokes_0", "Andover_1", "Bolton_0", "Annawan_0", "Brentsville_0"]: #"Dauberville_0", "Hillsdale_1", "Matoaca_0", "Norvelt_0", "Reyno_0", "Sawpit_0"]:
            continue
        scene_num += 1
        if scene in ["Azusa_0", "Caruthers_0", "Dunmor_0"]:
            continue
        # if scene_num == 200:
        #     break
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
        floorplan_1 = img_path_to_data(floorplan_path, (96,96))
        #6. get test trajs
        trajs_dir = config["testdataset"] + scene_id + '_' + str(floor)
        trajs_id = []
        for f in os.listdir(trajs_dir):
            if f.startswith('traj'):
                trajs_id.append(int(f.split('_')[1]))
        trajs_id.sort()
        # load desdf
        desdf_dir = scene_id
        if floor != 0:
            desdf_dir = scene_id + "_" + str(floor)
        desdf_file = os.path.join('/home/user/data/vis_nav/f3loc/data/desdf/', scene, "desdf.npy")

        desdf = np.load(desdf_file, allow_pickle=True).item()
        #7. loop through the trajs
        for i in range(10):
            # if i in [0,1,2,3,4] :
            #     continue
            floorplan_ary = np.array(Image.open(floorplan_path).convert('RGBA') ) # original size
            print("floorplan_ary.shape:", floorplan_ary.shape)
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
            cur_img_list = [] # for f3loc
            cur_pos_yaw_list = []
            context_size = config["context_size"]
            trajectory_to_execute = [[all_traj[i][0], all_traj[i][1], height] for i in range(start_time - context_size, start_time )]
            heading_to_execute = [[all_traj[i][2], all_traj[i][3], height] for i in range(start_time - context_size, start_time )]
            for i in range(len(trajectory_to_execute)):
                trajectory_to_execute[i] = np.array(trajectory_to_execute[i])
                heading_to_execute[i] = np.array(heading_to_execute[i])
            goal_pos = np.array([[all_traj[goal_time][0], all_traj[goal_time][1]]])
            current_position, current_heading_point = camera_direct_execute_traj(s, trajectory_to_execute[0], trajectory_to_execute, heading_to_execute, cur_obs_list, context_size)           
            collision = False
            
            short_exec=True
            metric_waipoint_spacing = config["metric_waypoint_spacing"]
            waypoint_spacing = config["waypoint_spacing"]
            arrive_th = config["arrive_th"]
            max_steps = -1 if not short_exec else 90
            step = 0
            save_num = 0
            save_state = []
            arrive = False
            turn = False
            posterior = None
            last_pos_yaw = None
            current_pos_yaw_f3 = None
            collision_num = 0
            step = 0
            step += 1
            traj_img_save_dir = os.path.join(img_save_dir, scene + '_' + traj_name)
            if not os.path.exists(traj_img_save_dir):
                os.makedirs(traj_img_save_dir)
            # skip = False
            while step <= max_steps:
                with Profiler("Simulator step"):
                    print('step: ', step)
                    if len(trajectory_to_execute) > 0:
                        print('execute actions')
                        # current_position, current_heading_point, collision, skip = camera_execute_actions_turn(s, current_position, current_heading_point, trajectory_to_execute, cur_obs_list, context_size, travers_map, save_state)
                        current_position, current_heading_point, collision, turn, posterior, current_pos_yaw_f3, last_pos_yaw = camera_execute_actions(s, current_position, trajectory_to_execute, cur_obs_list, context_size, travers_map, save_state, cur_img_list, cur_pos_yaw_list, floorplan_1, desdf, posterior, last_pos_yaw, mv_net, d_net, comp_net, device)
                        print("turn:", turn)
                        # print('len of cur_obs_list:', len(cur_obs_list))    
                        trajectory_to_execute = []
                    if collision:
                        print('into a stuck situation')
                        break
                    
                    # if skip:
                    #     break
                    
                    if len(cur_obs_list) == context_size:
                        print("generate actions")   
                        cur_obs = torch.cat(cur_obs_list, dim=0)
                        cur_pos = np.array([current_position[:2]])
                        cur_heading = np.array([current_heading_point[:2]])
                        print("current_pos:",cur_pos)
                        print("current_heading:", cur_heading)
                        # cur_heading_normed = cur_pos + (cur_heading - cur_pos) / np.linalg.norm(cur_heading - cur_pos)
                        # print("current position: ", current_position)   
                        # angle = np.random.uniform(-np.pi, np.pi)
                        # noise_magintude = np.random.uniform(0,0.5)
                        # noise = np.array([np.cos(angle), np.sin(angle)]) * noise_magintude  
                        # print("noise: ", noise)
                        # cur_noisy_pos = cur_pos + noise
                        # print("current position after noise: ", cur_pos)
                        print("distance to goal: ", np.linalg.norm(cur_pos - goal_pos)) 
                        if np.linalg.norm(cur_pos - goal_pos) < arrive_th:
                            print(scene + '_' + traj_name + 'arrive the goal!!!')                                   
                            arrive = True
                            break

                        current_pos_f3 = np.array([current_pos_yaw_f3[:2]])
                        current_pos_f3[0][0] = (current_pos_f3[0][0] - floorplan.shape[0] // 2) / 100
                        current_pos_f3[0][1] = (current_pos_f3[0][1] - floorplan.shape[1] // 2) / 100
                        current_heading_f3 = np.array([current_pos_f3[0] + [np.cos(current_pos_yaw_f3[2]), np.sin(current_pos_yaw_f3[2])]])
                        
                        print('current_heading_f3:', current_heading_f3)
                        #b. get the shortest path
                        start_pose = tuple((cur_pos * 10 + floorplan.shape[0] / 2.0).astype(int))   
                        end_pose = tuple((goal_pos * 10 + floorplan.shape[0] / 2.0).astype(int))
                        start_pose = (start_pose[0][1], start_pose[0][0])
                        end_pose = (end_pose[0][1], end_pose[0][0]) 
                        current_pos_f3 = torch.tensor(current_pos_f3, device=device, dtype=torch.float32)
                        current_heading_f3 = torch.tensor(current_heading_f3, device=device, dtype=torch.float32)   
                        # print('current_position_f3:', current_pos_f3)
                        if not g.has_node(end_pose):
                            nodes = np.array(g.nodes)
                            closest_node = tuple(nodes[np.argmin(np.linalg.norm(nodes - end_pose, axis=1))])
                            g.add_edge(closest_node, end_pose, weight=l2_distance(closest_node, end_pose))
                            print("add edge")

                        if not g.has_node(start_pose):
                            nodes = np.array(g.nodes)
                            closest_node = tuple(nodes[np.argmin(np.linalg.norm(nodes - start_pose, axis=1))])
                            g.add_edge(closest_node, start_pose, weight=l2_distance(closest_node, start_pose))
                            print("add edge")   
                            
                        path_map = np.array(nx.astar_path(g, start_pose, end_pose, heuristic=l2_distance))
                        path_map = (path_map - floorplan.shape[0] / 2.0) * 0.1
                          
                        shortest_path = path_map[:: 4]
                        shortest_path = shortest_path[:,[1, 0]]
                        
                        added_path = []
                        added_num = 10

                        for i in range(len(shortest_path) - 1):
                            for j in range(added_num):
                                x = (shortest_path[i][0] * (added_num - j) + shortest_path[i + 1][0] * j) / added_num
                                y = (shortest_path[i][1] * (added_num - j) + shortest_path[i + 1][1] * j) / added_num
                                added_path.append([x, y])
                        added_path = np.array(added_path)     
                        if len(added_path) == 0:
                            added_path = np.repeat(shortest_path, added_num, axis=0)     
                        tar = added_path[6:]
                        for i in range(len(added_path) - len(tar)):
                            tar = np.concatenate((tar, [tar[-1]]), axis=0) 
                        trajectory = np.concatenate((added_path, tar), axis=1)
                        if trajectory.shape[0] < 32:
                            for i in range(32 - trajectory.shape[0]):
                                trajectory = np.concatenate((trajectory, [trajectory[-1]]), axis=0)
                        shortest_path = trajectory[:32]
                        # print("shortest_path: ", shortest_path) 
                        # print("currnet position: ", cur_pos) 
                        # print("goal position: ", goal_pos)     
                        # last_row = shortest_path[-1:]
                        # shortest_path = np.vstack([shortest_path, np.repeat(last_row, 16, axis=0)])
                        shortest_actions = compute_actions(shortest_path, config)
                        # print("shortest_actions: ", shortest_actions * 0.045)   
                        # compute angel between current heading and shortest path heading
                        # if angel > 45 degree, turn to the direction of the shortest path
                        # print("current position: ", current_position)   
                        # print("current heading: ", current_heading_point)   
                        current_heading_yaw = np.arctan2(current_heading_point[1] - current_position[1], current_heading_point[0] - current_position[0])
                        shortest_heading_yaw = np.arctan2(shortest_path[1][1] - shortest_path[0][1], shortest_path[1][0] - shortest_path[0][0])
                        delta_yaw = (shortest_heading_yaw - current_heading_yaw + np.pi) % (2 * np.pi) - np.pi
                        print("delta_yaw: ", delta_yaw) 
                        angel = np.abs(delta_yaw) * 180 / np.pi
            
                        
                        # if angel > 120 and not turn and scene_num < 50:
                        #     print("current heading angel: ", angel)
                        #     print("turn to the direction of the shortest path")
                        #     current_heading_yaw = shortest_heading_yaw
                        #     current_heading_point[:2] = current_position[:2] + np.array([np.cos(current_heading_yaw), np.sin(current_heading_yaw)]) * 0.01
                        #     resized_img, _ = camera_set_and_record(s, current_position, current_heading_point)
                        #     for i in range(len(cur_obs_list)):
                        #        cur_obs_list.pop(0)
                        #        cur_obs_list.append(resized_img.unsqueeze(0))
                        #     cur_obs = torch.cat(cur_obs_list, dim=0)    
                        #     cur_heading = np.array([current_heading_point[:2]])
                            
                        # print("shortest_actions: ", shortest_actions * 0.045)
                        #c. get depth condition
                        outputlist = depth_generator(cur_obs, output_latent=True)   
                        depth_latent = outputlist.latent
                        depth_latent_list = list(torch.split(depth_latent, 1, dim=0))
                        for i in range(len(depth_latent_list)):
                            depth_latent_list[i] = depth_latent_list[i].squeeze(0)
                        
                        depth_latent = torch.cat(depth_latent_list, dim=0)  
                        depth_latent = depth_latent.unsqueeze(0).to(device)  
                        shortest_actions = torch.tensor(shortest_actions).to(device)
                        shortest_actions = shortest_actions.to(torch.float32)
                        shortest_actions = shortest_actions.unsqueeze(0)  
                    
                        print("current position: ", current_position)   
                        print("current heading: ", current_heading_point)                
                        actions_2d = execute_model(
                            model, 
                            cur_obs, 
                            current_pos_f3, 
                            current_heading_f3, 
                            cur_pos, 
                            cur_heading, 
                            goal_pos, 
                            shortest_path,
                            shortest_actions,
                            # cur_heading_normed, 
                            # cur_noisy_pos, 
                            depth_latent, 
                            metric_waipoint_spacing,
                            waypoint_spacing, 
                            device, 
                            noise_scheduler, 
                            floorplan_ary, 
                            floorplan_reiszed_path, 
                            os.path.join(traj_img_save_dir ,f'{save_num}.png')) # os.path.join(curr_dir, 'logs', f'{save_num}.png')
                        save_num += 1
                        for i in range(20):
                            action = actions_2d[i]
                            trajectory_to_execute.append(np.array([action[0], action[1], height]))
                        # print("trajectory_to_execute: ", trajectory_to_execute) 
                    else:
                        print("collect more context")
                        print(len(cur_obs_list))
                        frame = s.renderer.render(modes=("rgb"))
                        img = Image.fromarray((255 * np.concatenate(frame, axis=1)[:, :, :3]).astype(np.uint8))
                        resized_img = resize_and_aspect_crop(img, IMG_RESIZE_SIZE, IMAGE_ASPECT_RATIO)
                        cur_obs_list.append(resized_img.unsqueeze(0))
                    step += 1
            # if skip:
            #     continue
            save_state = np.array(save_state)
            state_save_file = os.path.join(traj_save_dir, scene + '_' + traj_name + '.txt')
            np.savetxt(state_save_file, save_state, fmt='%f')
        s.disconnect()

if __name__ == "__main__":
    # torch.cuda.set_device(0)
    config_path = '/home/user/data/vis_nav/iGibson/igibson/examples/scripts/config/test.yaml' 
    with open(config_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    checkpoint_path = config["checkpoint_path"]
    execute_navigation_task(checkpoint_path, config)