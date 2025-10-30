import numpy as np
import tqdm
import os

def judge_success(data, distance_th_times, collision_th, suc_dis, shortest_traj):
    # cal distance in shortest_traj
    shortest_dis = 0
    for i in range(len(shortest_traj)-1):
        shortest_dis += np.linalg.norm(shortest_traj[i][:2] - shortest_traj[i+1][:2])
    
    
    goal = shortest_traj[-1][:2]
    d_0 = np.linalg.norm(data[0][:2] - goal)
    collision_num = 0
    arrive = False
    cul_dis = 0
    lost = False    
    for i,d in enumerate(data):
        d_t = np.linalg.norm(d[:2] - goal)
        if i > 0:
            cul_dis += np.linalg.norm(d[:2] - data[i-1][:2])
        if collision_num >= collision_th:
            break
        if d[4] == 1 :
            collision_num += 1
        if np.linalg.norm(d[:2] - goal) < suc_dis:
            arrive = True
            break
        # if d[5] > 0.9:
        #     lost = True
        #     break
    return arrive, collision_num, shortest_dis, cul_dis, d_0, d_t

methods = ['loc_flona', 'f3_flona2', 'flona', 'F3_A-star_Random', 'F3_A-star_Random0', 'F3_A-star_Random_1', 'finetunedf3_flona', 'flona_plus', 'flona_turn']
# methods = ['01noisy_loc_flona', '03noisy_loc_flona', '05noisy_loc_flona', '10noisy_loc_flona']
traj_dir = '/home/user/data/vis_nav/iGibson/igibson/dataset/scenes_117/test/'


distance_th_times = 3
collision_th = [1, 10, 30, 50, 5000]
suc_dis = [0.25, 0.3, 0.35, 0.4]



# failednum=0
# success_folder = []
# for m in methods:
#     data_dir = os.path.join(m, 'img')
#     for d in os.listdir(data_dir):
#         imgs = os.listdir(os.path.join(data_dir, d))
#         num = len(imgs)
#         if num > 89:
#             failednum += 1
#         else:
#             success_folder.append(d)
# print('failednum:', failednum)

test_scenes2 = ["Stilwell_0", "Andover_0", "Beach_0", "Cooperstown_0", "Elmira_0", "Hillsdale_0", "Maryhill_0", "Nimmons_0", "Rancocas_0", "Sasakwa_0",  "Azusa_0"]
# loss_rate = 0
for c_th in collision_th:
    if c_th != 5000:
        continue
    for s_dis in suc_dis:
        if s_dis != 0.4:
            continue
        print('-------------------------------------')
        print('collision count th:', c_th, 'arrive th:', s_dis)
        for m in methods:
            if m != 'flona_plus':
                continue
            data_dir = os.path.join('/home/user/data/vis_nav/iGibson/igibson/examples/scripts/results', m, 'trajectory_turn')
            scenes = {}
            # loss_rate = 0
            for f in os.listdir(data_dir):
                
                # get the shortest trajectory
                f_splits = f.split('_')
                f_splits[-1] = f_splits[-1].split('.')[0]
                scene_floor = f_splits[0] + '_' + f_splits[1]
                if scene_floor not in scenes:
                    scenes[scene_floor] = {
                        'arrives': [],
                        'collision_nums': [],
                        'shortest_diss': [],
                        'cul_diss': [],
                        'SPL': [],
                        'SoftSPL': []
                    }
                # if scene_floor not in test_scenes2:
                #     continue
                traj_name = f_splits[2] + '_' + f_splits[3]
                shortest_traj_file = os.path.join(traj_dir, scene_floor, traj_name, traj_name+'.npy')
                shortest_traj_file = np.load(shortest_traj_file)
                # print("shape of shortest traj:", shortest_traj_file.shape)      
                # cal
                data = np.loadtxt(os.path.join(data_dir, f)) 
                arrive, collision_num, shortest_dis, cul_dis, d_0, d_t= judge_success(data, distance_th_times, c_th, s_dis, shortest_traj_file)
                # if lost :   
                #     continue
                scenes[scene_floor]['arrives'].append(arrive)
                scenes[scene_floor]['collision_nums'].append(collision_num)
                scenes[scene_floor]['shortest_diss'].append(shortest_dis)
                scenes[scene_floor]['cul_diss'].append(cul_dis)
                scenes[scene_floor]['SPL'].append(arrive * shortest_dis / max(cul_dis, shortest_dis))
                scenes[scene_floor]['SoftSPL'].append((1 - d_t / d_0) * shortest_dis / max(cul_dis, shortest_dis))
                # collision_nums.append(collision_num)
                # shortest_diss.append(shortest_dis)
                # cul_diss.append(cul_dis)
                # SPL.append(arrive * shortest_dis / max(cul_dis, shortest_dis))
                # SoftSPL.append((1 - d_t / d_0) * shortest_dis / max(cul_dis, shortest_dis))
            
            

for scene_floor in scenes:
    print('scene_floor:', scene_floor, "-----SR:", np.mean(scenes[scene_floor]['arrives']), "SPL:", np.mean(scenes[scene_floor]['SPL']), "SoftSPL:", np.mean(scenes[scene_floor]['SoftSPL']), 'collision mean nums:', np.mean(scenes[scene_floor]['collision_nums']))
            # collision_nums_of_success = [collision_nums[i] for i in range(len(arrives)) if arrives[i]]
            # print('method:', m, "-----mean coll:", np.mean(collision_nums), "min coll:", np.min(collision_nums), "max coll:", np.max(collision_nums))
            
            # print("loss rate:", loss_rate)  
            # print('arrive rate:', np.mean(arrives))
                # print('collision mean nums:', np.mean(collision_nums))
            
            
