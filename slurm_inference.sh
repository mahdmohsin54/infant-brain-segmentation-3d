#!/bin/bash
#SBATCH --job-name=iseg_infer
#SBATCH --account=idrees_lab_iacc
#SBATCH --partition=interactive_gpu
#SBATCH --qos=debug_iacc
#SBATCH --gres=gpu:nvidia_rtx_a4000:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/iseg_infer_%j.out
#SBATCH --error=logs/iseg_infer_%j.err

set -e
cd $HOME/iseg2019
mkdir -p logs predictions

setup_accre_software_stack
module load cuda/12.6 python/3.12.4
source $HOME/envs/iseg/bin/activate

python run_inference.py \
    --checkpoint ./checkpoints/best_model.pth \
    --test_dir ./data/preprocessed/iSeg-2019-Testing \
    --output_dir ./predictions \
    --patch_size 64 \
    --overlap 0.5

echo "Done! Predictions in ./predictions/"