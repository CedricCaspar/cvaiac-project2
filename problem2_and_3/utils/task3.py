import numpy as np

from task1 import get_iou


# def random_sample_int(source, size):
#     if source == size:
#         return np.arange(source)
#     elif source > size:
#         return np.random.choice(source, size=size, replace=False)
#     else:
#         return np.concatenate([np.arange(source),np.random.choice(source, size=size-source, replace=True)])
    
def random_sample_array(source, size):
    num_elements = len(source)
    if num_elements == size:
        return source
    elif num_elements > size:
        return np.random.choice(num_elements, size=size, replace=False)
    else:
        return np.concatenate([source,np.random.choice(num_elements, size=size-num_elements, replace=True)])

def sample_proposals(pred, target, xyz, feat, config, train=False):
    '''
    Task 3
    a. Using the highest IoU, assign each proposal a ground truth annotation. For each assignment also
       return the IoU as this will be required later on.
    b. Sample 64 proposals per scene. If the scene contains at least one foreground and one background
       proposal, of the 64 samples, at most 32 should be foreground proposals. Otherwise, all 64 samples
       can be either foreground or background. If there are less background proposals than 32, existing
       ones can be repeated.
       Furthermore, of the sampled background proposals, 50% should be easy samples and 50% should be
       hard samples when both exist within the scene (again, can be repeated to pad up to equal samples
       each). If only one difficulty class exists, all samples should be of that class.
    input
        pred (N,7) predicted bounding box labels
        target (M,7) ground truth bounding box labels
        xyz (N,512,3) pooled point cloud
        feat (N,512,C) pooled features
        config (dict) data config containing thresholds
        train (string) True if training
    output
        assigned_targets (64,7) target box for each prediction based on highest iou
        xyz (64,512,3) indices 
        feat (64,512,C) indices
        iou (64,) iou of each prediction and its assigned target box
    useful config hyperparameters
        config['t_bg_hard_lb'] threshold background lower bound for hard difficulty
        config['t_bg_up'] threshold background upper bound
        config['t_fg_lb'] threshold foreground lower bound
        config['num_fg_sample'] maximum allowed number of foreground samples
        config['bg_hard_ratio'] background hard difficulty ratio (#hard samples/ #background samples)
    '''
    iou = get_iou(pred, target) #(N,M) pairwise iou
    num_proposals = 64

    # Task A.
    # Get the index of the maximum value for each row
    max_indices = np.argmax(iou, axis=1)
    max_position = np.unravel_index(max_indices, iou.shape)[1]

    # Initialize arrays to store assigned targets, xyz, feat, and IoU
    # N = len(pred)
    # assigned_targets = np.zeros((N, 7))
    # assigned_xyz = np.zeros((N, 512, 3))
    # assigned_feat = np.zeros((N, 512, feat.shape[2]))  # Assuming pred.shape[1] is the feature dimension
    # iou_values = np.zeros(N)

    # Assign each proposal its corresponding ground truth annotation and store IoU

    if not train:
        assigned_targets = target[max_indices]
        assigned_xyz = xyz[max_position]
        assigned_feat = feat[max_position]
        iou_samples = iou[np.arange(len(pred)), max_position]
    else:
        iou_samples = iou[np.arange(len(pred)), max_position]
        # Subtask B ---------------------------

        # Match GT to sample
        gt_max_indices = np.argmax(iou, axis=0)
        gt_max_position = np.unravel_index(gt_max_indices, iou.shape)[0]
        iou_gt = iou[gt_max_indices, np.arange(len(target))]
        gt_max_indices = gt_max_indices[iou_gt>0]
        gt_max_position = gt_max_position[iou_gt>0]
        iou_gt = iou_gt[iou_gt>0]

        # Match samples to GT, determine if maximal proposals are 
        # bg_weak / bg_strong / fg
        easy_bg_index = np.where(iou_samples < config['t_bg_hard_lb'])[0]
        hard_bg_index = np.where( np.logical_and(iou_samples < config['t_bg_up'], iou_samples >= config['t_bg_hard_lb']) )[0]
        bg_index = np.where(iou_samples < config['t_bg_up'])[0]
        fg_index = np.where(iou_samples >= config['t_fg_lb'])[0]

        # TODO append iou to foreground where we matched GT to sample
        iou_samples = np.concatenate([iou_samples, iou_gt])
        fg_index = np.concatenate([fg_index, gt_max_position]) # FIXME removed +len(fg_index)
        # IDEA we don't actually need to flip, since the last values in the array are already inserted in the "flipped order"
        #append gt_fg_index+len(fg_index) to fg_index

        

        # Count elements
        total_elements = len(pred)
        easy_bg_num_elements = len(easy_bg_index)
        hard_bg_num_elmenets = len(hard_bg_index)
        bg_total_num_elments = len(bg_index)
        fg_num_elements = len(fg_index)


        if total_elements == fg_num_elements >0:
            # (1) If there are only foreground proposals in a scene, all 64 samples should be foreground
            chosen_fg_indices = random_sample_array(fg_index,num_proposals)
            chosen_bg_indices = np.array([])
        elif total_elements == bg_total_num_elments == 0:
            # (2) If there are only background proposals in a scene, all 64 samples should be background

            # Background proposal sampling: 50% of the sampled background proposals should be
            # easy background samples and the remaining 50% should be hard background samples
            # when both exist within the scene (again, can be repeated to pad up to equal samples
            # each, if odd number of samples need to be selected, it should be from the easy sample
            # pool). If only one difficulty class exists, all samples should be of that class.

            chosen_fg_indices = np.array([])
            if easy_bg_num_elements == 0:
                chosen_bg_indices = random_sample_array(hard_bg_index, num_proposals)
            elif hard_bg_num_elmenets == 0:
                chosen_bg_indices = random_sample_array(easy_bg_index,num_proposals)
            else:
                hard_samples = np.floor(num_proposals*config['bg_hard_ratio'])
                easy_samples = num_proposals-hard_samples

                chosen_bg_indices_easy = random_sample_array(easy_bg_index, size=easy_samples) 
                chosen_bg_indices_hard = random_sample_array(hard_bg_index, size=hard_samples)
                chosen_bg_indices = np.concatenate([chosen_bg_indices_hard,chosen_bg_indices_easy])
        else:
            # (3) If the scene contains both foreground and background proposal
            # - (3-1) if there are more than 32 foreground samples, foreground proposals should be sampled until 32. 
            #    The remaining 32 will then be background samples
            if (fg_num_elements) > num_proposals//2:
                chosen_fg_indices = random_sample_array(fg_index,num_proposals//2)
                chosen_bg_indices = random_sample_array(bg_index, num_proposals//2)

            elif (fg_num_elements) < num_proposals//2:
            # - (3-2) if there are less than 32 foreground samples, all foreground samples should be taken, 
            #     and the remaining should be sampled from the background proposals such that a total of 64 are sampled per scene.
                chosen_fg_indices = fg_index
                chosen_bg_indices = random_sample_array(bg_index, num_proposals-fg_num_elements)
            else:
                # There exactly 32 foreground samples
                chosen_fg_indices = fg_index
                chosen_bg_indices = random_sample_array(bg_index, num_proposals-fg_num_elements)

        # When matching ground truth to proposal, if a proposal is considered positive due
        # to the highest ground truth IoU criteria, it should be considered a new sample (i.e.
        # repeated) with the new ground truth annotation.

        assigned_targets = target #np.concatenate([target,target])
        assigned_xyz = xyz
        assigned_feat = feat
        # iou_values = iou[np.arange(len(pred)), max_indices] IOUS are done at the very beginning

        print("FG indices: ",chosen_fg_indices.shape)
        print("BG indices: ",chosen_bg_indices.shape)


        #--------------- assigned_targets
        assigned_targets_fg = assigned_targets[chosen_fg_indices]
        assigned_targets_bg = assigned_targets[chosen_bg_indices]
        assigned_targets = np.concatenate([assigned_targets_fg, assigned_targets_bg])

        #---------------- assigned_xyz
        assigned_xyz_fg = assigned_xyz[chosen_fg_indices]
        assigned_xyz_bg = assigned_xyz[chosen_bg_indices]
        assigned_xyz = np.concatenate([assigned_xyz_fg, assigned_xyz_bg])

        #---------------- assigned_feat
        assigned_feat_fg = assigned_feat[chosen_fg_indices]
        assigned_feat_bg = assigned_feat[chosen_bg_indices]
        assigned_feat = np.concatenate([assigned_feat_fg, assigned_feat_bg])

        #---------------- iou_values
        iou_values_fg = iou_samples[chosen_fg_indices]
        iou_values_bg = iou_samples[chosen_bg_indices]
        iou_samples = np.concatenate([iou_values_fg, iou_values_bg])



    print("====CONCLUDED====")
    print("Assigned targets [64, 7]:     ", assigned_targets.shape)
    print("Assigned xyz     [64, 512, 3]:", assigned_xyz.shape)
    print("Assigned feat    [64, 512, C]:", assigned_feat.shape)
    print("IOU calues       [64,]:       ", iou_samples.shape)
        
        
    return assigned_targets, assigned_xyz, assigned_feat, iou_samples

if __name__ == '__main__':
    from testing_dataset_NO_HANDIN import DatasetLoader
    import yaml

    my_config =  yaml.safe_load("""{'root_dir': '/srv/beegfs-benderdata/scratch/ac_course/data/project_2', 'batch_size': 6, 'delta': 1.0, 'max_points': 512, 'num_samples': 64, 'num_fg_sample': 32, 'bg_hard_ratio': 0.5, 't_fg_lb': 0.55, 't_bg_hard_lb': 0.05, 't_bg_up': 0.45}""")
    print("---___--- Running manual tests ---___---")

    train = True
    if(train):
        print("Runnign TRAIN")
        ds = DatasetLoader(config=my_config, split='train')
    else:
        print("Running TEST")
        ds = DatasetLoader(config=my_config, split='val')
    

    ds.collate_batch(ds)