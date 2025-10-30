import logging
import os
import argparse
import shutil
from sys import platform
import glob
from typing import Tuple, List
import math
import json
import time

import numpy as np
from PIL import Image, ImageDraw
import igibson
from igibson.render.mesh_renderer.mesh_renderer_settings import MeshRendererSettings
from igibson.render.profiler import Profiler
from igibson.scenes.gibson_indoor_scene import StaticIndoorScene
from igibson.simulator import Simulator

ENABLE_TIME = True
now = time.perf_counter
# ------------------------------- 强健的删除 -------------------------------

def safe_remove_path(path: str):
    """
    强制删除文件/目录/符号链接（即使是坏链接）。
    """
    if not os.path.lexists(path):
        return
    try:
        if os.path.islink(path):
            os.unlink(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    except FileNotFoundError:
        pass


# ------------------------------- 工具函数 -------------------------------

def load_floor_count(scene_path: str) -> int:
    """读取楼层数量"""
    floors_file = os.path.join(scene_path, "floors.txt")
    if not os.path.exists(floors_file):
        return 1
    with open(floors_file, 'r') as f:
        return len([line for line in f.readlines() if line.strip() != ""])


def load_floor_heights(scene_path: str) -> List[float]:
    """读取每层的高度值"""
    floors_file = os.path.join(scene_path, "floors.txt")
    if not os.path.exists(floors_file):
        return []
    vals: List[float] = []
    with open(floors_file, 'r') as f:
        for line in f:
            s = line.strip()
            if s != "":
                vals.append(float(s))
    return vals


def load_transform_params(scene_path: str, floor_id: int) -> Tuple[float, float, float]:
    """
    读取第 floor_id 层的变换参数
    返回 (scale, offset_x, offset_y)
    """
    scale_file = os.path.join(scene_path, "scale.txt")
    offset_file = os.path.join(scene_path, "offset.txt")
    
    # 读取 scale
    scale = 1.0
    if os.path.exists(scale_file):
        with open(scale_file, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip() != ""]
            if floor_id < len(lines):
                scale = float(lines[floor_id])
    
    # 读取 offset
    offset_x, offset_y = 0.0, 0.0
    if os.path.exists(offset_file):
        with open(offset_file, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip() != ""]
            if floor_id < len(lines):
                parts = lines[floor_id].split()
                if len(parts) >= 2:
                    offset_x = float(parts[0])
                    offset_y = float(parts[1])
    
    return scale, offset_x, offset_y

def load_scene_objects(scene_path: str, scene_name: str):
    """
    加载场景的 JSON 文件，如果存在同名 JSON 则返回对象列表
    
    Args:
        scene_path: 场景目录路径
        scene_name: 场景名称
    
    Returns:
        objects_by_floor: 字典 {floor_id: [object_list]}，如果没有 JSON 返回 None
    """
    json_file = os.path.join(scene_path, f"{scene_name}.json")
    
    # 检查 JSON 文件是否存在
    if not os.path.exists(json_file):
        return None
    
    try:
        with open(json_file, 'r') as f:
            objects_list = json.load(f)  # 直接是对象列表
        
        # 按楼层组织对象
        objects_by_floor = {}
        
        for obj in objects_list:
            # 检查必需字段
            if "floor" not in obj:
                continue
            if "position" not in obj or len(obj["position"]) < 2:
                continue
            
            # 获取楼层信息（JSON 中 floor 是 1-based）
            floor = obj["floor"]
            floor_id = floor - 1  # 转换为 0-based 索引
            
            # 按楼层分组
            if floor_id not in objects_by_floor:
                objects_by_floor[floor_id] = []
            
            objects_by_floor[floor_id].append(obj)
        
        if objects_by_floor:
            print(f"    ✓ Loaded object JSON: {os.path.basename(json_file)}")
            for floor_id in sorted(objects_by_floor.keys()):
                print(f"      Floor {floor_id}: {len(objects_by_floor[floor_id])} objects")
        else:
            print(f"    ✗ No valid objects found in JSON")
            return None
        
        return objects_by_floor
    
    except Exception as e:
        print(f"    ✗ Error loading JSON {json_file}: {e}")
        import traceback
        traceback.print_exc()
        return None

def save_object_info(traj_dir: str, 
                     obj: dict, 
                     scale: float, 
                     offset_x: float, 
                     offset_y: float):
    """
    保存轨迹对应的 object 信息到 object/object.json
    
    Args:
        traj_dir: 轨迹目录
        obj: 对象信息字典（来自原始 JSON）
        scale: 坐标变换 scale 参数
        offset_x: 坐标变换 x 偏移
        offset_y: 坐标变换 y 偏移
    """
    object_dir = os.path.join(traj_dir, "object")
    os.makedirs(object_dir, exist_ok=True)
    
    # 提取对象信息（字段名与原始 JSON 一致）
    object_category = obj.get("object_category", "unknown")
    object_id = obj.get("object_id", "unknown")
    position = obj.get("position", [0, 0, 0])
    
    # 计算在 floorplan 上的像素坐标
    if len(position) >= 2:
        px, py = world_to_floorplan(position[0], position[1], scale, offset_x, offset_y)
        floorplan_pos = [px, py]
    else:
        floorplan_pos = [0, 0]
    
    # 构建输出 JSON（保持与原始 JSON 相同的字段名）
    object_info = {
        "object_category": object_category,
        "object_id": object_id,
        "position": position,
        "floorplan_pos": floorplan_pos
    }
    
    # 保存 JSON
    json_path = os.path.join(object_dir, "object.json")
    with open(json_path, 'w') as f:
        json.dump(object_info, f, indent=2)

def _process_and_save_single_frame(args):
    """
    处理并保存单帧的 RGB 和 Depth（顶层函数，用于多进程）
    
    Args:
        args: (frame_index, rgb_array, depth_array, rgb_dir, depth_dir)
    """
    import numpy as np
    from PIL import Image
    import os
    
    p, rgb_array, depth_array, rgb_dir, depth_dir = args
    
    # 处理并保存 RGB
    rgb_uint8 = (255 * rgb_array[:, :, :3]).astype(np.uint8)
    Image.fromarray(rgb_uint8).save(os.path.join(rgb_dir, f"rgb_{p}.png"))
    
    # 处理并保存 Depth
    depth_m = np.linalg.norm(depth_array[:, :, :3], axis=2)
    depth_m = np.clip(depth_m + 1e-8, None, 10) * 25.5
    depth_uint8 = depth_m.astype(np.uint8)
    Image.fromarray(depth_uint8).save(os.path.join(depth_dir, f"depth_{p}.png"))
    
    return p  # 返回索引，用于进度跟踪

def copy_floorplan(scene_path: str, scene_name: str, dst_dir: str, floor_id: int):
    """
    复制指定楼层的平面图到输出目录
    查找 denoise_after_dilate_{floor_id}.png 并复制为 floorplan.png
    """
    src = os.path.join(scene_path, f"denoise_after_dilate_{floor_id}.png")
    dst = os.path.join(dst_dir, "floorplan.png")
    print(src)
    if os.path.exists(src):
        shutil.copy2(src, dst)
        print(f"    Copied floorplan for floor {floor_id}: {os.path.basename(src)}")
    else:
        print(f"    Warning: Floorplan not found: {src}")


def sample_valid_trajectory(scene: StaticIndoorScene, floor_id: int, min_distance=5.0, max_attempts=200):
    """
    在指定楼层随机采样一条满足最小长度要求的有效轨迹，并在相邻点之间插值
    
    插值规则：
    - 对于原始轨迹中的相邻两点 (x, y) 和 (x', y')
    - 在它们之间插入中点 ((x+x')/2, (y+y')/2)
    - 原始轨迹有 N 个点，插值后有 2N-1 个点
    
    Args:
        scene: StaticIndoorScene 对象
        floor_id: 楼层索引
        min_distance: 最小轨迹长度（米）
        max_attempts: 最大尝试次数
    
    Returns:
        interpolated_path: 插值后的路径，numpy array of shape (M, 2)，M = 2N-1
        geo: 原始路径的测地距离（插值前的距离）
    """
    for _ in range(max_attempts):
        try:
            # 1. 随机采样起点和终点
            rp1 = scene.get_random_point(floor_id)
            rp2 = scene.get_random_point(floor_id)
            
            # 2. 检查采样是否成功
            if rp1 is None or rp2 is None:
                continue
            
            # 3. 提取坐标（取前两维 x, y）
            p1 = rp1[1][:2]
            p2 = rp2[1][:2]
            
            # 4. 使用 iGibson 的 A* 算法计算最短路径
            path, geo = scene.get_shortest_path(floor_id, p1, p2, entire_path=True)
            
            # 5. 检查路径是否有效且满足最小长度要求
            if path is not None and geo is not None and geo >= min_distance:
                # 6. 将路径转换为 numpy 数组
                path_array = np.array(path, dtype=np.float32)  # shape: (N, 2)
                
                # 7. 开始插值操作
                N = len(path_array)  # 原始路径点数
                
                # 8. 特殊情况：如果只有一个点，无法插值，直接返回
                if N == 1:
                    return path_array, float(geo)
                
                # 9. 创建新的轨迹列表，用于存储插值后的点
                interpolated_points = []
                
                # 10. 遍历原始轨迹的相邻点对
                for i in range(N):
                    # 11. 添加当前原始点
                    interpolated_points.append(path_array[i])
                    
                    # 12. 如果不是最后一个点，在当前点和下一个点之间插值
                    if i < N - 1:
                        # 13. 获取当前点和下一个点的坐标
                        x, y = path_array[i]       # 第 i 个点
                        x_next, y_next = path_array[i + 1]  # 第 i+1 个点
                        
                        # 14. 计算中点坐标
                        x_mid = (x + x_next) / 2.0
                        y_mid = (y + y_next) / 2.0
                        
                        # 15. 将中点添加到插值点列表
                        interpolated_points.append(np.array([x_mid, y_mid], dtype=np.float32))
                
                # 16. 将列表转换为 numpy 数组
                interpolated_path = np.array(interpolated_points, dtype=np.float32)
                
                # 17. 验证插值结果的长度
                # 原始 N 个点 → 插值后 2N-1 个点
                # 例如：3个点 → 5个点（点0, 中点0-1, 点1, 中点1-2, 点2）
                expected_length = 2 * N - 1
                assert len(interpolated_path) == expected_length, \
                    f"插值错误: 期望 {expected_length} 个点，实际 {len(interpolated_path)} 个点"
                
                # 18. 返回插值后的路径和原始测地距离
                return interpolated_path, float(geo)
                
        except Exception:
            # 19. 如果出现任何异常，继续尝试下一次采样
            continue
    
    # 20. 如果所有尝试都失败，返回 None
    return None, None

def sample_object_goal_trajectory(scene: StaticIndoorScene, 
                                   floor_id: int, 
                                   goal_position: List[float],
                                   min_distance: float = 5.0, 
                                   max_attempts: int = 200):
    """
    采样一条以指定物体位置为终点的轨迹
    
    Args:
        scene: StaticIndoorScene 对象
        floor_id: 楼层索引
        goal_position: 目标物体的 [x, y, z] 坐标
        min_distance: 最小轨迹长度（米）
        max_attempts: 最大尝试次数
    
    Returns:
        interpolated_path: 插值后的路径
        geo: 原始路径的测地距离
    """
    # 提取目标点的 x, y 坐标
    goal_xy = np.array([goal_position[0], goal_position[1]], dtype=np.float32)
    
    for _ in range(max_attempts):
        try:
            # 随机采样起点
            rp1 = scene.get_random_point(floor_id)
            
            
            # 检查采样是否成功
            if rp1 is None:
                continue
            
            # 提取起点坐标
            p1 = rp1[1][:2]
            
            # 使用固定的终点（物体位置）
            p2 = goal_xy
            
            if ENABLE_TIME:
                scene_t = now()
            
            # 使用 iGibson 的 A* 算法计算最短路径
            path, geo = scene.get_shortest_path(floor_id, p1, p2, entire_path=True)
            
            if ENABLE_TIME:
                print(f"[TIME] SCENE_total(collect_a_single_trajectory_and_maybe_invalid) = {now() - scene_t:.3f}s")
            
            # 检查路径是否有效且满足最小长度要求
            if path is not None and geo is not None and geo >= min_distance:
                # 将路径转换为 numpy 数组
                path_array = np.array(path, dtype=np.float32)
                N = len(path_array)
                
                # 特殊情况：只有一个点
                if N == 1:
                    return path_array, float(geo)
                
                # 插值操作（与原函数相同）
                interpolated_points = []
                for i in range(N):
                    interpolated_points.append(path_array[i])
                    if i < N - 1:
                        x, y = path_array[i]
                        x_next, y_next = path_array[i + 1]
                        x_mid = (x + x_next) / 2.0
                        y_mid = (y + y_next) / 2.0
                        interpolated_points.append(np.array([x_mid, y_mid], dtype=np.float32))
                
                interpolated_path = np.array(interpolated_points, dtype=np.float32)
                
                # 验证插值结果
                expected_length = 2 * N - 1
                assert len(interpolated_path) == expected_length, \
                    f"插值错误: 期望 {expected_length} 个点，实际 {len(interpolated_path)} 个点"
                
                return interpolated_path, float(geo)
                
        except Exception:
            continue
    
    return None, None

def path_directions(path_xy: np.ndarray) -> np.ndarray:
    """计算路径上每个点的前进方向向量"""
    n = len(path_xy)
    dirs = np.zeros((n, 2), dtype=np.float32)
    for i in range(n):
        if i == 0 and n > 1:
            v = path_xy[1] - path_xy[0]
        elif i > 0:
            v = path_xy[i] - path_xy[i - 1]
        else:
            v = np.array([1.0, 0.0], dtype=np.float32)
        norm = np.linalg.norm(v)
        dirs[i] = (v / norm) if norm > 1e-8 else np.array([1.0, 0.0], dtype=np.float32)
    return dirs


def world_to_floorplan(x: float, y: float, scale: float, offset_x: float, offset_y: float) -> Tuple[int, int]:
    """
    将世界坐标 (x, y) 转换为平面图像素坐标
    返回 (pixel_x, pixel_y)，向下取整
    """
    px = int(x * scale + offset_x)
    py = int(y * scale + offset_y)
    return px, py


def draw_trajectory_on_floorplan(floorplan_path: str, 
                                  traj_xy: np.ndarray, 
                                  scale: float, 
                                  offset_x: float, 
                                  offset_y: float,
                                  output_path: str):
    """
    在平面图上绘制轨迹点
    每隔 1/10 的路径点数（向上取整）标记一个红点
    """
    if not os.path.exists(floorplan_path):
        print(f"    Warning: Floorplan not found for trajectory visualization: {floorplan_path}")
        return
    
    # 加载平面图
    img = Image.open(floorplan_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    
    # 计算采样间隔
    n_points = len(traj_xy)
    interval = math.ceil(n_points / 10)  # 向上取整
    
    # 绘制红点
    radius = 3  # 红点半径
    for i in range(0, n_points, interval):
        x, y = traj_xy[i]
        px, py = world_to_floorplan(x, y, scale, offset_x, offset_y)
        
        # 绘制圆形红点
        draw.ellipse([px - radius, py - radius, px + radius, py + radius], 
                     fill='red', outline='red')
    
    if n_points > 0:
        x_start, y_start = traj_xy[0]  # 起点
        px_start, py_start = world_to_floorplan(x_start, y_start, scale, offset_x, offset_y)
        
        # 绘制蓝色圆点（起点）
        draw.ellipse([px_start - radius, py_start - radius, 
                     px_start + radius, py_start + radius], 
                     fill='blue', outline='blue')
        
    if n_points > 1:
        x_end, y_end = traj_xy[-1]  # 终点
        px_end, py_end = world_to_floorplan(x_end, y_end, scale, offset_x, offset_y)
        
        # 绘制绿色圆点（终点）
        draw.ellipse([px_end - radius, py_end - radius, 
                     px_end + radius, py_end + radius], 
                     fill='green', outline='green')
    
    # 保存图像
    img.save(output_path)


# def render_traj(sim: Simulator, 
#                 traj_xy_dir: np.ndarray, 
#                 floor_height: float, 
#                 out_dir: str, 
#                 traj_id: int,
#                 scene_path: str,
#                 scene_name: str,
#                 floor_id: int):
#     """
#     沿轨迹渲染 RGB 和深度图像，保存相机位姿，并生成轨迹可视化
#     """
#     os.makedirs(out_dir, exist_ok=True)
    
#     rgb_dir = os.path.join(out_dir, "rgb")
#     depth_dir = os.path.join(out_dir, "depth")
#     os.makedirs(rgb_dir, exist_ok=True)
#     os.makedirs(depth_dir, exist_ok=True)
    
#     poses = []

#     for p, (x, y, dx, dy) in enumerate(traj_xy_dir):
#         # 修改后的相机高度：楼层高度 + 0.85米
#         z = floor_height + 0.85
#         # 目标点也在同一高度，保持平视
#         tar_x, tar_y, tar_z = x + dx, y + dy, floor_height + 0.85

#         if ENABLE_TIME:
#             scene_t = now()
        
#         sim.renderer.set_camera([float(x), float(y), float(z)],
#                                 [float(tar_x), float(tar_y), float(tar_z)],
#                                 [0.0, 0.0, 1.0])

#         if ENABLE_TIME:
#             print(f"[TIME] SCENE_total(init_the_camra_at_a_step) = {now() - scene_t:.3f}s")
        
#         if ENABLE_TIME:
#             scene_t = now()
            
#         with Profiler("Render"):
#             frames = sim.renderer.render(modes=("rgb", "3d"))   #调整渲染器里面的参数
#             #所有的点并行，同时渲染图片
        
#         if ENABLE_TIME:
#             print(f"[TIME] SCENE_total(time_costs_for_taking_a_picture) = {now() - scene_t:.3f}s")
        
#         rgb_frame = frames[0]
#         depth_frame = frames[1]

#         if ENABLE_TIME:
#             scene_t = now()
        
#         # 保存 RGB 图像
#         # 把rgb_frame改成256 * 256
#         #smi.render
#         Image.fromarray((255 * rgb_frame[:, :, :3]).astype(np.uint8)).save(
#             os.path.join(rgb_dir, f"rgb_{p}.png")
#         )
        
#         if ENABLE_TIME:
#             print(f"[TIME] SCENE_total(save_a_rgb_picture) = {now() - scene_t:.3f}s")
        
#         # 修正深度图处理：直接使用深度通道
#         # depth_frame[:, :, 2] 是距离相机的深度值（单位：米）
#         # dep_m = depth_frame[:, :, 2]  # 深度值，单位：米
#         # dep_mm = (dep_m * 1000.0).astype(np.uint16)  # 转换为毫米
#         # if traj_id == 1:
#         #     print(dep_mm)
        
#         if ENABLE_TIME:
#             scene_t = now()
        
#         depth_m = np.linalg.norm(depth_frame[:, :, :3], axis=2)
#         # depth /= depth.max()
#         # depth_mm = (depth_m * 1000.0).astype(np.uint16)
#         # if traj_id == 1:
#         #     print(depth_mm)
#         # Image.fromarray(depth_mm).save(os.path.join(out_dir, f"dep_{p}.png"))
#         #print("depth_m.min(): ", depth_m.min(), '\n', "depth_m.max(): ", depth_m.max(), '\n')
#         depth_m = np.clip(depth_m + 1e-8, None, 10) * 25.5
#         depth_vis = ((depth_m - depth_m.min()) / (depth_m.max() - depth_m.min() + 1e-8) * 255).astype(np.uint8)
#         depth_m = depth_m.astype(np.uint8)
#         #print("depth_m.min(): ", depth_m.min(), '\n', "depth_m.max(): ", depth_m.max(), '\n')
#         Image.fromarray(depth_m).save(os.path.join(depth_dir, f"depth_{p}.png"))

#         if ENABLE_TIME:
#             print(f"[TIME] SCENE_total(calculate_and_save_the_depth_picture) = {now() - scene_t:.3f}s")
        
#         poses.append([x, y, tar_x, tar_y])

#     if ENABLE_TIME:
#         save = now()

#     # 保存位姿数据
#     poses = np.asarray(poses, dtype=np.float32)
#     np.savetxt(os.path.join(out_dir, f"traj_{traj_id}.txt"), poses, fmt="%.6f", delimiter=" ")
#     np.save(os.path.join(out_dir, f"traj_{traj_id}.npy"), poses)
    
#     # 生成轨迹可视化图
#     # 读取变换参数
#     scale, offset_x, offset_y = load_transform_params(scene_path, floor_id)
    
#     # 获取平面图路径
#     scene_out_parent = os.path.dirname(out_dir)
#     floorplan_path = os.path.join(scene_out_parent, "floorplan.png")
    
#     # 提取轨迹的 XY 坐标
#     traj_xy = traj_xy_dir[:, :2]
    
#     # 生成可视化图像
#     traj_vis_path = os.path.join(out_dir, f"traj_{traj_id}.png")
#     draw_trajectory_on_floorplan(floorplan_path, traj_xy, scale, offset_x, offset_y, traj_vis_path)
    
#     if ENABLE_TIME:
#         print(f"[TIME] SCENE_total(save_the_data_of_a_single_directory) = {now() - save:.3f}s")
    
#     if ENABLE_TIME:
#         print(f"[TIME] SCENE_total(collect_a_single_trajectory) = {now() - scene_t:.3f}s")

def render_traj(sim: Simulator, 
                traj_xy_dir: np.ndarray, 
                floor_height: float, 
                out_dir: str, 
                traj_id: int,
                scene_path: str,
                scene_name: str,
                floor_id: int):
    """
    沿轨迹渲染 RGB 和深度图像，保存相机位姿，并生成轨迹可视化
    优化版本：先收集所有帧，再并行保存
    """
    os.makedirs(out_dir, exist_ok=True)
    
    rgb_dir = os.path.join(out_dir, "rgb")
    depth_dir = os.path.join(out_dir, "depth")
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    
    poses = []
    
    # ===== 阶段 1: 收集所有帧数据（不保存图片）=====
    print(f"    [Phase 1/2] Rendering {len(traj_xy_dir)} frames...")
    
    if ENABLE_TIME:
        render_t = now()
    
    # 存储所有帧的数组
    all_rgb_arrays = []
    all_depth_arrays = []
    
    for p, (x, y, dx, dy) in enumerate(traj_xy_dir):
        # 相机高度：楼层高度 + 0.85米
        z = floor_height + 0.85
        tar_x, tar_y, tar_z = x + dx, y + dy, floor_height + 0.85

        if ENABLE_TIME:
            scene_t = now()
        
        sim.renderer.set_camera([float(x), float(y), float(z)],
                                [float(tar_x), float(tar_y), float(tar_z)],
                                [0.0, 0.0, 1.0])

        if ENABLE_TIME:
            print(f"  [TIME] Step {p}: Init camera = {now() - scene_t:.3f}s")
        
        if ENABLE_TIME:
            scene_t = now()
            
        with Profiler("Render"):
            frames = sim.renderer.render(modes=("rgb", "3d"))
        
        if ENABLE_TIME:
            print(f"  [TIME] Step {p}: Render = {now() - scene_t:.3f}s")
        
        # 只存储数组，不保存图片
        rgb_frame = frames[0]
        depth_frame = frames[1]
        
        all_rgb_arrays.append(rgb_frame)
        all_depth_arrays.append(depth_frame)
        
        poses.append([x, y, tar_x, tar_y])
    
    if ENABLE_TIME:
        total_render_time = now() - render_t
        print(f"[TIME] Phase 1 - Total render time: {total_render_time:.3f}s")
        print(f"[TIME] Phase 1 - Average per frame: {total_render_time / len(traj_xy_dir):.3f}s")
    
    # ===== 阶段 2: 并行保存所有图片 =====
    print(f"    [Phase 2/2] Saving {len(all_rgb_arrays)} images in parallel...")
    
    if ENABLE_TIME:
        save_t = now()
    
    from multiprocessing import Pool, cpu_count
    
    # 准备所有参数
    save_args = [
        (p, all_rgb_arrays[p], all_depth_arrays[p], rgb_dir, depth_dir)
        for p in range(len(all_rgb_arrays))
    ]
    
    # 并行保存（使用所有 CPU 核心，但不超过 32）
    num_workers = min(cpu_count(), 44)
    
    # ===== 修改：使用顶层函数 =====
    with Pool(processes=num_workers) as pool:
        pool.map(_process_and_save_single_frame, save_args)
    # ================================
    
    if ENABLE_TIME:
        total_save_time = now() - save_t
        print(f"[TIME] Phase 2 - Total save time: {total_save_time:.3f}s")
        print(f"[TIME] Phase 2 - Average per frame: {total_save_time / len(all_rgb_arrays):.3f}s")
        print(f"[TIME] Phase 2 - Used {num_workers} worker processes")
    
    # ===== 阶段 3: 保存 pose 数据和可视化 =====
    poses = np.asarray(poses, dtype=np.float32)
    np.savetxt(os.path.join(out_dir, f"traj_{traj_id}.txt"), poses, fmt="%.6f", delimiter=" ")
    np.save(os.path.join(out_dir, f"traj_{traj_id}.npy"), poses)
    
    # 生成轨迹可视化图
    scale, offset_x, offset_y = load_transform_params(scene_path, floor_id)
    scene_out_parent = os.path.dirname(out_dir)
    floorplan_path = os.path.join(scene_out_parent, "floorplan.png")
    traj_xy = traj_xy_dir[:, :2]
    traj_vis_path = os.path.join(out_dir, f"traj_{traj_id}.png")
    draw_trajectory_on_floorplan(floorplan_path, traj_xy, scale, offset_x, offset_y, traj_vis_path)

# ------------------------------- 主流程 -------------------------------

def process_scene(dataset_path: str,
                  scene_name: str,
                  output_path: str,
                  num_trajectories: int = 200,
                  min_distance: float = 5.0,
                  headless: bool = True):
    """处理单个场景的完整流程"""
    scene_src = os.path.join(dataset_path, scene_name)
    print(f"\n{'='*70}\nProcessing scene: {scene_name}\n{'-'*70}")

    # 1) 加载场景元数据
    
    if ENABLE_TIME:
        scene_t = now()
    
    print("  [1/4] Load scene metadata ...")
    num_floors = load_floor_count(scene_src)
    floor_heights = load_floor_heights(scene_src)
    print(f"    Floors : {num_floors}")
    if floor_heights:
        for i, h in enumerate(floor_heights):
            print(f"      Floor {i}: {h:.3f} m")

    if ENABLE_TIME:
        print(f"[TIME] SCENE_total(load_meta_data) = {now() - scene_t:.3f}s")
    
    # ===== 新增：加载 Object JSON（如果存在）=====
    print("  [1.5/4] Check for object goal JSON ...")
    objects_by_floor = load_scene_objects(scene_src, scene_name)
    is_object_goal_scene = objects_by_floor is not None
    
    if is_object_goal_scene:
        print(f"    ✓ Object goal mode enabled")
        for floor_id, objs in objects_by_floor.items():
            print(f"      Floor {floor_id}: {len(objs)} objects")
    else:
        print(f"    ○ Standard navigation mode (no object JSON)")
    # ==========================================

    # 2) 初始化模拟器并加载场景
    print("  [2/4] Init simulator & import scene ...")
    
    if ENABLE_TIME:
        scene_t = now()
    
    settings = MeshRendererSettings(enable_shadow=True, msaa=False)
    if platform == "darwin":
        settings.texture_scale = 0.5
    
    sim = Simulator(
        mode="headless" if headless else "gui_interactive",
        image_width=256,
        image_height=256,
        rendering_settings=settings,
    )
    
    try:
        scene = StaticIndoorScene(scene_name, build_graph=True)
        sim.import_scene(scene)
        print("    ✓ Scene loaded.")
    except Exception as e:
        print(f"    ✗ Error loading scene: {e}")
        sim.disconnect()
        return False

    if ENABLE_TIME:
        print(f"[TIME] SCENE_total(init_simulator) = {now() - scene_t:.3f}s")

    # 3) 逐层生成轨迹
    print("  [3/4] Generate trajectories ...")
    total = 0
    dataset_name = os.path.basename(os.path.normpath(dataset_path))
    dataset_out_root = os.path.join(output_path, f"{dataset_name}_train")
    os.makedirs(dataset_out_root, exist_ok=True)

    for f in range(num_floors):
        # 场景输出目录名：场景名_楼层号
        scene_out_name = f"{scene_name}_{f}"
        scene_out_dir = os.path.join(dataset_out_root, scene_out_name)

        # 如果目录已存在，清空内容
        
        if ENABLE_TIME:
            scene_t = now()
        
        if os.path.exists(scene_out_dir):
            print(f"    Clearing existing output dir: {scene_out_dir}")
            safe_remove_path(scene_out_dir)
        os.makedirs(scene_out_dir, exist_ok=True)

        if ENABLE_TIME:
            print(f"[TIME] SCENE_total(remove_the_last_dir) = {now() - scene_t:.3f}s")
        
        # 复制对应楼层的平面图
        copy_floorplan(scene_src, scene_name, scene_out_dir, f)

        h = floor_heights[f] if f < len(floor_heights) else 0.0
        floor_objects = None
        if is_object_goal_scene and f in objects_by_floor:
            floor_objects = objects_by_floor[f]
            print(f"\n    Floor {f} (h={h:.3f} m): target {num_trajectories} trajs (OBJECT GOAL mode), min_len={min_distance}m")
            print(f"      Available objects: {len(floor_objects)}")
        else:
            print(f"\n    Floor {f} (h={h:.3f} m): target {num_trajectories} trajs (RANDOM mode), min_len={min_distance}m")

        succeed, attempts = 0, 0
        max_attempts = num_trajectories * 6

        while succeed < num_trajectories and attempts < max_attempts:
            attempts += 1
            # ===== 新增：根据模式选择不同的采样函数 =====
            if floor_objects is not None and len(floor_objects) > 0:
                # Object Goal 模式：随机选择一个物体作为目标
                target_obj = floor_objects[np.random.randint(0, len(floor_objects))]
                goal_position = target_obj["position"]
                
                if ENABLE_TIME:
                    scene_t = now()
                
                path_xy, geo = sample_object_goal_trajectory(
                    scene, f, goal_position, min_distance=min_distance
                )
                
                if ENABLE_TIME:
                    print(f"[TIME] SCENE_total(collect_a_single_trajectory) = {now() - scene_t:.3f}s")
                
            else:
                
                if ENABLE_TIME:
                    scene_t = now()
                
                # 标准模式：随机起点和终点
                path_xy, geo = sample_valid_trajectory(
                    scene, f, min_distance=min_distance
                )
                
                if ENABLE_TIME:
                    print(f"[TIME] SCENE_total(collect_a_single_trajectory) = {now() - scene_t:.3f}s")
                
                target_obj = None
            # ============================================
            if path_xy is None:
                continue

            dirs = path_directions(path_xy)
            traj = np.concatenate([path_xy, dirs], axis=1)  # [N,4] = [x,y,dx,dy]

            traj_dir = os.path.join(scene_out_dir, f"traj_{succeed}")
            
            # 如果轨迹目录已存在，清空
            if os.path.exists(traj_dir):
                safe_remove_path(traj_dir)

            try:
                
                if ENABLE_TIME:
                    scene_t = now()
                
                render_traj(sim, traj, h, traj_dir, succeed, scene_src, scene_name, f)
                # ===== 新增：如果是 object goal，保存 object 信息 =====
                if target_obj is not None:
                    scale, offset_x, offset_y = load_transform_params(scene_src, f)
                    save_object_info(traj_dir, target_obj, scale, offset_x, offset_y)
                # ================================================
                succeed += 1
                total += 1
                
                if ENABLE_TIME:
                    print(f"[TIME] SCENE_total(render_a_trajectory) = {now() - scene_t:.3f}s")
                
                if succeed % 10 == 0:
                    print(f"      Progress: {succeed}/{num_trajectories}")
            except Exception as e:
                print(f"      Warn: failed to render traj {succeed}: {e}")

        print(f"      ✓ Floor {f}: generated {succeed} trajs.")

    sim.disconnect()
    print(f"\n  ✓ Scene done: total trajectories = {total}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="iGibson HM3D Data Collection (using your local scenes)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  # Process entire dataset
  python collect_data.py --dataset_path ./hm3d --output_path ./ --headless
  
  # Process single scene
  python collect_data.py --dataset_path ./hm3d/00006-HkseAnWCgqk --output_path ./ --headless
""")
    parser.add_argument('--dataset_path', type=str, required=True, 
                       help='Path to dataset root or single scene directory')
    parser.add_argument('--output_path', type=str, required=True, 
                       help='Where to write <dataset>_train')
    parser.add_argument('--num_trajectories', type=int, default=200, 
                       help='Trajectories per floor')
    parser.add_argument('--min_distance', type=float, default=5.0, 
                       help='Minimum geodesic length (meters)')
    parser.add_argument('--headless', action='store_true', 
                       help='Run headless (no GUI)')
    parser.add_argument('--scene_name', type=str, default=None, 
                       help='Only process a specific scene name (deprecated, use single scene path instead)')
    args = parser.parse_args()

    # ===== 修改点 1: 智能判断输入是单场景还是数据集 =====
    def is_single_scene(path):
        """判断路径是否为单个场景目录"""
        # 检查是否包含必需的场景文件
        has_mesh = os.path.exists(os.path.join(path, "mesh_z_up.obj"))
        has_floors = os.path.exists(os.path.join(path, "floors.txt"))
        has_trav = any(f.startswith("floor_trav_") and f.endswith(".png") 
                      for f in os.listdir(path) if os.path.isfile(os.path.join(path, f)))
        return has_mesh and has_floors and has_trav
    
    input_path = os.path.abspath(args.dataset_path)
    is_single_scene_input = is_single_scene(input_path)
    
    # ===== 修改点 2: 确定数据集名称和场景列表 =====
    if is_single_scene_input:
        # 单场景模式
        scene_name = os.path.basename(input_path)
        parent_dir = os.path.dirname(input_path)
        dataset_name = os.path.basename(parent_dir)  # 使用父目录名作为数据集名
        scenes = [scene_name]
        dataset_root = parent_dir  # 场景实际所在的父目录
        
        print("\n" + "="*70)
        print("Mode: Single Scene")
        print("="*70)
        print(f"Scene path   : {input_path}")
        print(f"Scene name   : {scene_name}")
        print(f"Dataset name : {dataset_name}")
    else:
        # 数据集模式
        dataset_root = input_path
        dataset_name = os.path.basename(input_path.rstrip('/'))
        
        if args.scene_name:
            # 指定了特定场景
            scenes = [args.scene_name]
        else:
            # 处理所有场景
            scenes = [d for d in os.listdir(dataset_root) 
                     if os.path.isdir(os.path.join(dataset_root, d))]
        
        print("\n" + "="*70)
        print("Mode: Dataset")
        print("="*70)
        print(f"Dataset path : {dataset_root}")
        print(f"Dataset name : {dataset_name}")
    # ================================================

    # 创建输出目录
    out_dir = os.path.join(args.output_path, f"{dataset_name}_train")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Output path  : {out_dir}")
    print(f"Trajectories : {args.num_trajectories} per floor")
    print(f"Min length   : {args.min_distance} m")
    print(f"Headless     : {args.headless}")
    print(f"iGibson data : {igibson.ig_dataset_path}")
    print("="*70 + "\n")

    print(f"Found {len(scenes)} scene(s) to process.")

    ok, fail = 0, 0
    for i, scn in enumerate(scenes, 1):
        print("\n" + "="*70)
        print(f"[{i}/{len(scenes)}] {scn}")
        print("="*70)
        try:
            # ===== 修改点 3: 使用 dataset_root 而不是 args.dataset_path =====
            if process_scene(dataset_root, scn, args.output_path,
                             num_trajectories=args.num_trajectories,
                             min_distance=args.min_distance,
                             headless=args.headless):
                ok += 1
            else:
                fail += 1
        except Exception as e:
            print(f"\n✗ Error processing scene {scn}: {e}")
            import traceback
            traceback.print_exc()
            fail += 1

    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    print(f"Total scenes: {len(scenes)}")
    print(f"Successful : {ok}")
    print(f"Failed     : {fail}")
    print("="*70)
    print("\n✓ Dataset generation complete!")
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()