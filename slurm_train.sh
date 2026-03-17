#!/bin/bash
#SBATCH --job-name=iseg_train
#SBATCH --account=idrees_lab_iacc
#SBATCH --partition=interactive_gpu
#SBATCH --qos=debug_iacc
#SBATCH --gres=gpu:nvidia_rtx_a4000:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/iseg_train_%j.out
#SBATCH --error=logs/iseg_train_%j.err

set -e
cd $HOME/iseg2019
mkdir -p logs checkpoints

setup_accre_software_stack
module load cuda/12.6 python/3.12.4

VENV_DIR=$HOME/envs/iseg
if [ ! -d "$VENV_DIR" ]; then
    python -m venv $VENV_DIR
    source $VENV_DIR/bin/activate
    pip install --upgrade pip
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    pip install nibabel simpleitk numpy scipy scikit-image tqdm tensorboard
else
    source $VENV_DIR/bin/activate
fi

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"

CHECKPOINT="./checkpoints/resume_checkpoint.pth"
FINAL="./checkpoints/final_model.pth"

if [ -f "$FINAL" ]; then
    echo "Training already complete."
    exit 0
fi

RESUME_FLAG=""
if [ -f "$CHECKPOINT" ]; then
    echo "Resuming from checkpoint"
    RESUME_FLAG="--resume $CHECKPOINT"
fi

python run_train.py \
    --data_dir ./data/preprocessed \
    --epochs 800 \
    --batch_size 2 \
    --patch_size 64 \
    --lr 1e-3 \
    --num_workers 4 \
    --gpus 0 \
    --time_limit 25 \
    $RESUME_FLAG

# Stop if user wants to stop
if [ -f "$HOME/iseg2019/STOP_TRAINING" ]; then
    echo "STOP_TRAINING found. Stopping chain."
    rm -f "$HOME/iseg2019/STOP_TRAINING"
    exit 0
fi

# Stop if done
if [ -f "$FINAL" ]; then
    echo "Training COMPLETE!"
    exit 0
fi

# Otherwise resubmit
echo "Resubmitting next chunk..."
sbatch slurm_train.sh