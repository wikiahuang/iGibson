'''
generate a dataset:
--scene_0:
|--<dataset_name>
|   |--<scene_0>
|   |-----floor_plan.png
|   |-----<traj>
|   |----------traj_0.txt
|   |----------traj_1.txt
|   |----------......
|   |-----<obs>
|   |----------<obs_0>
|   |----------------obs_0_1.png
|   |----------------obs_0_2.png
|   |----------------......
|   |----------<obs_1>
|   |----------------obs_1_0.png
|   |----------------obs_1_1.png
|   |----------------......
|   |----------......
|   |--<scene_1>
|   |-----......
'''
import logging
import os
from sys import platform

import numpy as np
from PIL import Image
import igibson
from igibson.render.mesh_renderer.mesh_renderer_settings import MeshRendererSettings
from igibson.render.profiler import Profiler
from igibson.scenes.gibson_indoor_scene import StaticIndoorScene
from igibson.simulator import Simulator




def main(selection="user", headless=False, short_exec=False):
    """
    Prompts the user to select any available non-interactive scene and loads it.
    Shows how to load directly scenes without the Environment interface
    Shows how to sample points in the scene and how to compute geodesic distance and the shortest path
    """
    print("*" * 80 + "\nDescription:" + main.__doc__ + "*" * 80)
    scene_name = "Quantico"
    domain_rand = False
    domain_rand_interval = 50
    object_rand = False
    scene_id = 460
    settings = MeshRendererSettings(enable_shadow=True, msaa=False)
    # Reduce texture scale for Mac.
    if platform == "darwin":
        settings.texture_scale = 0.5
    s = Simulator(
        mode="gui_interactive" if not headless else "headless",
        image_width=512,
        image_height=512,
        rendering_settings=settings,
    )

    scene = StaticIndoorScene(
        scene_id,
        build_graph=True,
    )
    s.import_scene(scene)

    # Shows how to sample points in the scene
    np.random.seed(0)
    for _ in range(10):
        random_floor = scene.get_random_floor()
        p1 = scene.get_random_point(random_floor)[1]   # world coordinate (metric) ans sample is based on pixel
        p2 = scene.get_random_point(random_floor)[1]
        shortest_path, geodesic_distance = scene.get_shortest_path(random_floor, p1[:2], p2[:2], entire_path=True)
        print("Random point 1: {}".format(p1))
        print("Random point 2: {}".format(p2))
        print("Geodesic distance between p1 and p2: {}".format(geodesic_distance))
        print("Shortest path from p1 to p2: {}".format(shortest_path))
        
        #get the direction at each point
        dir = np.zeros((len(shortest_path),2), dtype = float)
        for i, (x,y) in enumerate(shortest_path):
            if i == 0:
                dir[i] = shortest_path[i+1] - shortest_path[i]
                dir[i] = dir[i] / np.linalg.norm(dir[i])
                continue
            dir[i] = shortest_path[i] - shortest_path[i-1]
            dir[i] = dir[i] / np.linalg.norm(dir[i])
        
        traj = np.concatenate((shortest_path, dir), axis=1) 

        current_directory = os.path.dirname(os.path.abspath(__file__))
        traj_path = os.path.join(current_directory,"..", "dataset", scene_id, "traj")
        os.makedirs(traj_path, exist_ok=True)
        save_traj_dir = os.path.join(traj_path, "traj_" + _ + ".txt")
        np.savetxt(save_traj_dir, traj, fmt='%f', delimiter=' ')


        save_img_dir = os.path.join(current_directory, "..","dataset", scene_id, "obs_" + _)
        os.makedirs(save_img_dir, exist_ok=True)

        for i in range(len(traj)):
            if domain_rand and i % domain_rand_interval == 0:
                scene.randomize_texture()
            x, y, dir_x, dir_y = [float(p) for p in traj[i]]
            z = 1.7
            tar_x = x + dir_x
            tar_y = y + dir_y
            tar_z = 1.4
            # cam_loc = np.array([x, y, z])
            s.renderer.set_camera([x, y, z], [tar_x, tar_y, tar_z], [0, 0, 1])

            with Profiler("Render"):
                frame = s.renderer.render(modes=("rgb"))
            img = Image.fromarray((255 * np.concatenate(frame, axis=1)[:, :, :3]).astype(np.uint8))
            img.save(os.path.join(save_img_dir, "{:05d}.png".format(i)))
        

    if not headless:
        input("Press enter")

    max_steps = -1 if not short_exec else 1000
    step = 0
    while step != max_steps:
        with Profiler("Simulator step"):
            s.step()
            step += 1

    s.disconnect()


def get_first_options():
    return get_available_g_scenes()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
