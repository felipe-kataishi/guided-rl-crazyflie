#!/bin/bash 
python main_learn.py  --environment 'waypointtracking' --algo 'ppo' --cpu 1 --training_steps 1e6 --obs 'kin_v2' --act 'srt' --multiagent false
python main_learn.py  --environment 'waypointtracking' --algo 'td3' --cpu 1 --training_steps 1e6 --obs 'kin_v2' --act 'srt' --multiagent false
