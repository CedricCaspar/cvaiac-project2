import numpy as np

from .task1 import get_iou

import logging

logging.basicConfig(format='%(message)s',level=logging.ERROR)


def random_sample(source, target_size):
    source_size = source.shape[1]
    if source_size == target_size:
        return source
    elif source_size > target_size:
        selected_items = np.random.choice(source_size, size=target_size, replace=False)
        return source[:,selected_items]
    else:
        selected_items = np.concatenate([np.arange(source_size), np.random.choice(source_size, size=target_size-source_size, replace=True)])
        return source[:,selected_items]
    
def background_sampling(easy_bg, hard_bg, num_proposals, config):
    
    easy_bg_num_elements = easy_bg.shape[1]
    hard_bg_num_elmenets = hard_bg.shape[1]
    
    if easy_bg_num_elements == 0:
        chosen_bg = random_sample(hard_bg, num_proposals)
    elif hard_bg_num_elmenets == 0:
        chosen_bg = random_sample(easy_bg, num_proposals)
    else:
        num_hard_samples = np.floor(num_proposals*config['bg_hard_ratio']).astype(int)
        num_easy_samples = num_proposals-num_hard_samples

        chosen_bg_easy = random_sample(easy_bg, num_easy_samples) 
        chosen_bg_hard = random_sample(hard_bg, num_hard_samples)
        chosen_bg = np.concatenate([chosen_bg_easy,chosen_bg_hard], axis=1)
        
    return chosen_bg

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
    
    #print("pred.shape: ", pred.shape)
    #print("xyz.shape: ", xyz.shape)
    #print("feat.shape: ", feat.shape)

    assert pred.shape[0] == xyz.shape[0] == feat.shape[0]
    
    np.set_printoptions(suppress=True)
    # Task A.
    # Get the index of the maximum value for each row
    max_indices = np.argmax(iou, axis=1) # (N,) (0 to size of target)
    
    
    #(sample#, target#, iou) [:,3]
    triplets = np.vstack([np.arange(len(pred)) ,max_indices, iou[np.arange(len(pred)), max_indices]])

    if not train:
        assigned_targets = target[triplets[1,:].astype(int)]
        assigned_xyz = xyz[triplets[0,:].astype(int)]
        assigned_feat = feat[triplets[0,:].astype(int)]
        iou_samples = triplets[2,:]
    else:
        # Subtask B ---------------------------

        # print(triplets[2,:])
        # print(iou[np.arange(len(pred)), max_indices])

        # Match samples to GT, determine if maximal proposals are 
        # bg_weak / bg_strong / fg

        easy_bg = triplets[:, triplets[2,:]< config['t_bg_hard_lb']]
        hard_bg = triplets[:, np.logical_and( triplets[2,:] < config['t_bg_up'],  triplets[2,:] >= config['t_bg_hard_lb'])]
        bg = triplets[:, triplets[2,:] < config['t_bg_up']]
        fg = triplets[:, triplets[2,:] >= config['t_fg_lb']]

        #logging.debug("Easy BG shape: %s",easy_bg.shape)
        #logging.debug("Hard BG shape: %s", hard_bg.shape)
        #logging.debug("Foreground shape: %s", fg.shape)

        # Extend FG samples by adding one FG march for each GT -> prediction matching
        #FIXME check if empty GT/only invalid gt matches == 0 break this step
        gt_max_indices = np.argmax(iou, axis=0)
        iou_gt = iou[gt_max_indices, np.arange(len(target))] #Compute to filter out matches = 0
        gt_target_indices = np.arange(len(gt_max_indices))
        gt_target_indices = gt_target_indices[iou_gt>0]
        gt_max_indices = gt_max_indices[iou_gt>0]
        iou_gt = iou_gt[iou_gt>0]
        if len(iou_gt) > 0:
            extended_triple = np.vstack([gt_max_indices ,gt_target_indices, iou_gt ])

            #logging.debug("Extension shape: %s", extended_triple.shape)
            fg = np.concatenate([fg,extended_triple], axis=1)
            #logging.debug("FG+extended_FG: %s", fg.shape)
        #else:
            #logging.warn("You encountered an empty FG match!")
        

        # Count elements
        total_elements = len(pred)
        easy_bg_num_elements = easy_bg.shape[1]
        hard_bg_num_elmenets = hard_bg.shape[1]
        bg_total_num_elments = bg.shape[1]
        fg_num_elements = fg.shape[1]


        if bg_total_num_elments == 0:
            # (1) If there are only foreground proposals in a scene, all 64 samples should be foreground
            chosen_fg = random_sample(fg, num_proposals)
            chosen_bg = np.empty((3, 0))
        elif fg_num_elements == 0:
            # (2) If there are only background proposals in a scene, all 64 samples should be background

            # Background proposal sampling: 50% of the sampled background proposals should be
            # easy background samples and the remaining 50% should be hard background samples
            # when both exist within the scene (again, can be repeated to pad up to equal samples
            # each, if odd number of samples need to be selected, it should be from the easy sample
            # pool). If only one difficulty class exists, all samples should be of that class.

            chosen_fg = np.empty((3, 0))
            chosen_bg = background_sampling(easy_bg, hard_bg, num_proposals, config)

        else:
            # (3) If the scene contains both foreground and background proposal
            # - (3-1) if there are more than 32 foreground samples, foreground proposals should be sampled until 32. 
            #    The remaining 32 will then be background samples
            #FIXME check how we get the background samples (specific ratios? Or any BG)

            if fg_num_elements > config['num_fg_sample']:
                chosen_fg = random_sample(fg, config['num_fg_sample'])
                chosen_bg = background_sampling(easy_bg, hard_bg, num_proposals - config['num_fg_sample'], config)

            elif fg_num_elements < config['num_fg_sample']:
            # - (3-2) if there are less than 32 foreground samples, all foreground samples should be taken, 
            #     and the remaining should be sampled from the background proposals such that a total of 64 are sampled per scene.
                chosen_fg = fg
                chosen_bg = background_sampling(easy_bg, hard_bg, num_proposals - fg_num_elements, config)
            else:
                # There exactly 32 foreground samples
                chosen_fg = fg
                chosen_bg = background_sampling(easy_bg, hard_bg, num_proposals - fg_num_elements, config)

        #logging.debug("Chosen FG: %s", chosen_fg.shape)
        #logging.debug("Chosen BG: %s", chosen_bg.shape)

        #--------------- assigned_targets
        assigned_targets_fg = target[chosen_fg[1,:].astype(int)]
        assigned_targets_bg = target[chosen_bg[1,:].astype(int)]
        assigned_targets = np.concatenate([assigned_targets_fg, assigned_targets_bg])

        #---------------- assigned_xyz
        assigned_xyz_fg = xyz[chosen_fg[0,:].astype(int)]
        assigned_xyz_bg = xyz[chosen_bg[0,:].astype(int)]
        assigned_xyz = np.concatenate([assigned_xyz_fg, assigned_xyz_bg])

        #---------------- assigned_feat
        assigned_feat_fg = feat[chosen_fg[0,:].astype(int)]
        assigned_feat_bg = feat[chosen_bg[0,:].astype(int)]
        assigned_feat = np.concatenate([assigned_feat_fg, assigned_feat_bg])

        #---------------- iou_values
        iou_values_fg = chosen_fg[2,:]
        iou_values_bg = chosen_bg[2,:]
        iou_samples = np.concatenate([iou_values_fg, iou_values_bg])



    #logging.debug("====CONCLUDED====")
    #logging.debug("Assigned targets [64, 7]:     %s", assigned_targets.shape)
    #logging.debug("Assigned xyz     [64, 512, 3]:%s", assigned_xyz.shape)
    #logging.debug("Assigned feat    [64, 512, C]:%s", assigned_feat.shape)
    #logging.debug("IOU calues       [64,]:       %s", iou_samples.shape)

    return assigned_targets, assigned_xyz, assigned_feat, iou_samples

if __name__ == '__main__':
    from testing_dataset_NO_HANDIN import DatasetLoader
    import yaml

    print("To print the debug statements modify the configuration at the top of the file to")
    print("logging.basicConfig(format='%(message)s',level=logging.DEBUG)")

    my_config =  yaml.safe_load("""{'root_dir': '/srv/beegfs-benderdata/scratch/ac_course/data/project_2', 'batch_size': 6, 'delta': 1.0, 'max_points': 512, 'num_samples': 64, 'num_fg_sample': 32, 'bg_hard_ratio': 0.5, 't_fg_lb': 0.55, 't_bg_hard_lb': 0.05, 't_bg_up': 0.45}""")
    logging.debug("---___--- Running manual tests ---___---")

    train = True
    if(train):
        logging.debug("Runnign TRAIN")
        ds = DatasetLoader(config=my_config, split='train')
    else:
        logging.debug("Running TEST")
        ds = DatasetLoader(config=my_config, split='val')
    

    ds.collate_batch(ds)
    