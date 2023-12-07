import numpy as np

from task1 import get_iou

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
        ...

    print("====CONCLUDED====")
    print(assigned_targets.shape, "==", "(300, 7)")
        
        
    return assigned_targets, assigned_xyz, assigned_feat, iou_values

if __name__ == '__main__':
    from testing_dataset_NO_HANDIN import DatasetLoader
    import yaml

    my_config =  yaml.safe_load("""{'root_dir': '/srv/beegfs-benderdata/scratch/ac_course/data/project_2', 'batch_size': 6, 'delta': 1.0, 'max_points': 512, 'num_samples': 64, 'num_fg_sample': 32, 'bg_hard_ratio': 0.5, 't_fg_lb': 0.55, 't_bg_hard_lb': 0.05, 't_bg_up': 0.45}""")
    print("---___--- Running manual tests ---___---")

    train = False
    if(train):
        print("Runnign TRAIN")
        ds = DatasetLoader(config=my_config, split='train')
    else:
        print("Running TEST")
        ds = DatasetLoader(config=my_config, split='val')
    

    ds.collate_batch(ds)