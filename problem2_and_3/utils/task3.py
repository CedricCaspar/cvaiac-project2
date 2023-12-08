import numpy as np

from .task1 import get_iou


def random_sample_int(source, size):
    if source == size:
        return np.arange(source)
    elif source > size:
        return np.random.choice(source, size=size, replace=False)
    else:
        return np.concatenate([np.arange(source),np.random.choice(source, size=size-source, replace=True)])
    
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

    # Initialize arrays to store assigned targets, xyz, feat, and IoU
    # N = len(pred)
    # assigned_targets = np.zeros((N, 7))
    # assigned_xyz = np.zeros((N, 512, 3))
    # assigned_feat = np.zeros((N, 512, feat.shape[2]))  # Assuming pred.shape[1] is the feature dimension
    # iou_values = np.zeros(N)

    # Assign each proposal its corresponding ground truth annotation and store IoU

    if not train:
        assigned_targets = target[max_indices]
        assigned_xyz = xyz[max_indices]
        assigned_feat = feat[max_indices]
        iou_values = iou[np.arange(len(pred)), max_indices]
    else:
        # Subtask B ---------------------------
        # CHECK Assumption, we reject all samples which we can't clearly attribute to FG or BG

        # 0. Determine if MAXIMAL proposals are 
        #  - BG weak
        #  - BG strong
        #  - FG
        iou_values = iou[np.arange(len(pred)), max_indices]
        lower_bg_mask = iou_values < config['t_bg_hard_lb'] 
        upper_bg_mask = (iou_values < config['t_bg_up']) >= config['t_bg_hard_lb'] #LUCA: this is probably not correct?
        #upper_bg_mask = np.logical_and(iou_values < config['t_bg_up'], iou_values >= config['t_bg_hard_lb']) #LUCA: this would be my suggestion ? 
        combined_bg_mask = lower_bg_mask | upper_bg_mask #LUCA: maybe use np.logical_or() instead just to be sure?
        #combined_bg_mask = np.logical_or(lower_bg_mask, upper_bg_mask) #LUCA
        fg_mask = iou_values >= config['t_fg_lb']

        # Count elements
        total_elements = len(pred)
        l_bg_num_elements = np.count_nonzero(lower_bg_mask)
        u_bg_num_elmenets = np.count_nonzero(upper_bg_mask)
        bg_total_num_elments = np.count_nonzero(combined_bg_mask)
        fg_num_elements = np.count_nonzero(fg_mask)

        if total_elements == fg_num_elements:
            # (1) If there are only foreground proposals in a scene, all 64 samples should be foreground
            # TODO what if there are exactly 64 elements already?
            chosen_fg_indices = np.random.choice(fg_num_elements, size=num_proposals, replace=True) #LUCA: I think replace should be false, because we don't want to sample the same element twice?
            chosen_bg_indices = np.array()
        elif total_elements == bg_total_num_elments:
            # (2) If there are only background proposals in a scene, all 64 samples should be background

            # Background proposal sampling: 50% of the sampled background proposals should be
            # easy background samples and the remaining 50% should be hard background samples
            # when both exist within the scene (again, can be repeated to pad up to equal samples
            # each, if odd number of samples need to be selected, it should be from the easy sample
            # pool). If only one difficulty class exists, all samples should be of that class.
            #FIXME rename lower to easy & upper to hard in code, to avoid confusion

            chosen_fg_indices = np.array()
            if l_bg_num_elements == 0:
                chosen_bg_indices = random_sample_int(u_bg_num_elmenets, size=num_proposals) #np.random.choice(u_bg_num_elmenets, size=num_proposals, replace=True) #LUCA: I think replace should only be True if u_bg_num_elements < 32
                                                                                                          # If u_bg_num_elements > 32 we should set replace=False, because we don't want to sample the same element twice?
            elif u_bg_num_elmenets == 0:
                chosen_bg_indices = random_sample_int(l_bg_num_elements, size=num_proposals) #np.random.choice(l_bg_num_elements, size=num_proposals, replace=True) #LUCA: I think replace should only be True if l_bg_num_elements < 32
                                                                                                            # If l_bg_num_elements > 32 we should set replace=False, because we don't want to sample the same element twice?
            else:
                hard_samples = np.floor(num_proposals*config['bg_hard_ratio'])
                easy_samples = num_proposals-hard_samples
                # LUCA: I think here we need to make another distinction, if there are less than 32 easy or hard samples?
                #LUCA: Also I am not sure if np.random.choice can be applied to a mask? 
                #LUCA: I think we need to do replace=True if there are less than 32 easy samples and replace=False if there are more than 32 easy samples
                chosen_bg_indices_low = random_sample_array(lower_bg_mask, size=easy_samples) #np.random.choice(lower_bg_mask, size=easy_samples, replace=True)
                #LUCA: I think we need to do replace=True if there are less than 32 hard samples and replace=False if there are more than 32 hard samples
                chosen_bg_indices_high = random_sample_array(upper_bg_mask, size=hard_samples) #np.random.choice(upper_bg_mask, size=hard_samples, replace=True)
                chosen_bg_indices = np.concatenate([chosen_bg_indices_high,chosen_bg_indices_low])
                

        else:
            # (3) If the scene contains both foreground and background proposal
            # - (3-1) if there are more than 32 foreground samples, foreground proposals should be sampled until 32. 
            #    The remaining 32 will then be background samples
            if fg_num_elements > num_proposals//2:
                chosen_fg_indices = random_sample_int(fg_num_elements, size=num_proposals//2) # np.random.choice(fg_num_elements, size=num_proposals//2, replace=True)
                #LUCA: I think here we need another distinction, and dependding if bg_total_num_elements < 32 or not we need to set replace=True or False
                chosen_bg_indices = random_sample_int(bg_total_num_elments, size=num_proposals//2) #np.random.choice(bg_total_num_elments, size=num_proposals//2, replace=True)

            # - (3-2) if there are less than 32 foreground samples, all foreground samples should be taken, 
            #     and the remaining should be sampled from the background proposals such that a total of 64 are sampled per scene.
            elif fg_num_elements < num_proposals//2:
                chosen_fg_indices = np.arange(fg_num_elements)
                #LUCA: I think here we need another distinction, and dependding if bg_total_num_elements < 32 or not we need to set replace=True or False
                chosen_bg_indices = random_sample_int(bg_total_num_elments, size=num_proposals-fg_num_elements) #np.random.choice(bg_total_num_elments, size=num_proposals-fg_num_elements, replace=True)    
            else: #LUCA: I think we can combine this with the elif directly above and set it to <=? (ALSO here replace=True and repalce=False has an issue
                # There exactly 32 foreground samples
                chosen_fg_indices = np.arange(num_proposals//2)
                chosen_bg_indices = random_sample_int(bg_total_num_elments, size=num_proposals-fg_num_elements) # np.random.choice(bg_total_num_elments, size=num_proposals-fg_num_elements, replace=True)    

        # TODO WAT?!?!?!?
        # When matching ground truth to proposal, if a proposal is considered positive due
        # to the highest ground truth IoU criteria, it should be considered a new sample (i.e.
        # repeated) with the new ground truth annotation.

        print("MAX__IDX", max_indices) # Position of the best fitting box
        print("FG MASK", fg_mask) # Best fitting boxes above threshold
        print("CHOSEN IDX", chosen_fg_indices) # Which of the best fitting boxes we need to take
        
        # Get the largest value from each row
        assigned_targets = target[max_indices]
        assigned_xyz = xyz[max_indices]
        assigned_feat = feat[max_indices]
        iou_values = iou[np.arange(len(pred)), max_indices]


        #--------------- assigned_targets
        assigned_targets_fg = assigned_targets[fg_mask][chosen_fg_indices]
        assigned_targets_bg = assigned_targets[combined_bg_mask][chosen_bg_indices]
        assigned_targets = np.concatenate([assigned_targets_fg, assigned_targets_bg])

        #---------------- assigned_xyz
        assigned_xyz_fg = assigned_xyz[fg_mask][chosen_fg_indices]
        assigned_xyz_bg = assigned_xyz[combined_bg_mask][chosen_bg_indices]
        assigned_xyz = np.concatenate([assigned_xyz_fg, assigned_xyz_bg])

        #---------------- assigned_feat
        assigned_feat_fg = assigned_feat[fg_mask][chosen_fg_indices]
        assigned_feat_bg = assigned_feat[combined_bg_mask][chosen_bg_indices]
        assigned_feat = np.concatenate([assigned_feat_fg, assigned_feat_bg])

        #---------------- iou_values
        iou_values_fg = iou_values[fg_mask][chosen_fg_indices]
        iou_values_bg = iou_values[combined_bg_mask][chosen_bg_indices]
        iou_values = np.concatenate([iou_values_fg, iou_values_bg])


        # FIXME not said int the exercise, but do we need to shuffle the returned values to avoid always having the correct ones at the beginning?







    print("====CONCLUDED====")
    print("Assigned targets [64, 7]:     ", assigned_targets.shape)
    print("Assigned xyz     [64, 512, 3]:", assigned_xyz.shape)
    print("Assigned feat    [64, 512, C]:", assigned_feat.shape)
    print("IOU calues       [64,]:       ", iou_values.shape)
        
        
    return assigned_targets, assigned_xyz, assigned_feat, iou_values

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