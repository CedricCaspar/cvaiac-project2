#!/bin/bash
#SBATCH --job-name=train_job
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1 
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%j.out

# exit when any command fails
set -e

#export TMPDIR=/scratch/${USER}
#export SAVEDIR=/srv/beegfs-benderdata/scratch/${USER}/data/ex1_submission
# setup weights and biases
#export WANDB_API_KEY=$(cat "wandb.key")
#export WANDB_DIR=${TMPDIR}
#export WANDB_CACHE_DIR=${TMPDIR}
#export WANDB_CONFIG_DIR=${TMPDIR}

#mkdir -p ${TMPDIR}
# mkdir -p ${SAVEDIR}

# WANDB_API_KEY="6ed0bb9347de3ef0b36edc340740c6041b246739"
# wandb login $WANDB_API_KEY

source /srv/beegfs-benderdata/scratch/ac_course_10/data/conda/etc/profile.d/conda.sh
conda activate py39
cd /srv/beegfs-benderdata/scratch/${USER}/data/cvaiac2023-project2/problem2_and_3

#echo "WandB Login"
#wandb login

echo "Start Training"
python train.py
