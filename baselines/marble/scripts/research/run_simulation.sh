##!/bin/bash
#
## Define the path to the configuration file
#CONFIG_FILE="./configs/test_config" #config path for the research scenario
#
## Execute the simulation engine with the specified configuration
#python marble/main.py --config "$CONFIG_FILE"


#!/bin/bash

# 激活 conda 环境（假设 conda 已初始化，且环境名为 marble）
#source /d/Anaconda3/etc/profile.d/conda.sh   # 如果使用 Anaconda，路径可能是 ~/anaconda3/etc/profile.d/conda.sh
#conda activate marble

# Define the path to the configuration file
CONFIG_FILE="./configs/test_config"

# Execute the simulation engine with the specified configuration
python marble/main.py --config "$CONFIG_FILE"