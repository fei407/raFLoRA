#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
export PYTHONPATH="$(cd ../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"

model_name="Llama-3.2-3B"
output_dir_root="../outputs/$model_name"
datasets=("commonsense15k")

total_rounds=20
total_clients=100
participation_frac=0.1
fl_method="raflora"
seeds=(0)

data_distributions=("niid")
n_class_per_clients=(20)
niid_alphas=("1")

num_train_epochs=1
per_device_train_batch_size=4
per_device_eval_batch_size=4
learning_rate=5e-4

declare -A configs

configs["hetero1_rank_range"]="8 16 32 48 64"
configs["hetero1_rank_distribution"]="0.2 0.2 0.2 0.2 0.2"

config_names=("hetero1")

total_tasks=0
for dataset_name in "${datasets[@]}"; do
    for data_distribution in "${data_distributions[@]}"; do
        if [ "$data_distribution" == "iid" ]; then
            # iid: datasets × config_names × seeds
            total_tasks=$((total_tasks + ${#config_names[@]} * ${#seeds[@]}))
        elif [ "$data_distribution" == "niid" ]; then
            # niid: datasets × niid_alphas × config_names × seeds
            total_tasks=$((total_tasks + ${#niid_alphas[@]} * ${#config_names[@]} * ${#seeds[@]}))
        else
            # path: datasets × n_class_per_clients × config_names × seeds
            total_tasks=$((total_tasks + ${#n_class_per_clients[@]} * ${#config_names[@]} * ${#seeds[@]}))
        fi
    done
done

echo "=========================================="
echo "Total Tasks: $total_tasks"
echo "Datasets: ${datasets[*]}"
echo "Data Distributions: ${data_distributions[*]}"
echo "Seeds: ${seeds[*]}"
echo "Config Names: ${config_names[*]}"
if [[ " ${data_distributions[*]} " =~ " niid " ]]; then
    echo "NIID Alphas: ${niid_alphas[*]}"
fi
if [[ " ${data_distributions[*]} " =~ " class " ]]; then
    echo "Classes per Client: ${n_class_per_clients[*]}"
fi
echo "=========================================="
echo ""

current_task=0

for dataset_name in "${datasets[@]}"; do
    for data_distribution in "${data_distributions[@]}"; do

        if [ "$data_distribution" == "iid" ]; then
            niid_alpha_list=("1")
            n_class_list=("0")
        elif [ "$data_distribution" == "niid" ]; then
            niid_alpha_list=("${niid_alphas[@]}")
            n_class_list=("100")
        else
            niid_alpha_list=("1")
            n_class_list=("${n_class_per_clients[@]}")
        fi

        for niid_alpha in "${niid_alpha_list[@]}"; do
            for n_class_per_client in "${n_class_list[@]}"; do
                for seed in "${seeds[@]}"; do
                    for config_name in "${config_names[@]}"; do
                        current_task=$((current_task + 1))

                        rank_range="${configs[${config_name}_rank_range]}"
                        rank_distribution="${configs[${config_name}_rank_distribution]}"

                        if [ "$data_distribution" == "iid" ]; then
                            output_dir="${output_dir_root}/${dataset_name}/H100_${fl_method}-${data_distribution}-${config_name}-seed${seed}"
                        elif [ "$data_distribution" == "niid" ]; then
                            output_dir="${output_dir_root}/${dataset_name}/H100_${fl_method}-${data_distribution}-a${niid_alpha}-${config_name}-seed${seed}"
                        else
                            output_dir="${output_dir_root}/${dataset_name}/H100_${fl_method}-${data_distribution}-c${n_class_per_client}-${config_name}-seed${seed}"
                        fi

                        echo "=========================================="
                        echo "Task [$current_task/$total_tasks]"
                        echo "Dataset: $dataset_name"
                        echo "Distribution: $data_distribution"
                        if [ "$data_distribution" == "niid" ]; then
                            echo "NIID Alpha: $niid_alpha"
                            echo "Classes per Client: $n_class_per_client"
                        elif [ "$data_distribution" != "iid" ]; then
                            echo "Classes per Client: $n_class_per_client"
                        fi
                        echo "Seed: $seed"
                        echo "Config: $config_name"
                        echo "Rank Range: $rank_range"
                        echo "Rank Distribution: $rank_distribution"
                        echo "Output: $output_dir"
                        echo "=========================================="

                        python ../fed_finetuning.py \
                            --run_mode std \
                            --fl_method $fl_method \
                            --total_rounds $total_rounds \
                            --total_clients $total_clients \
                            --participation_frac $participation_frac \
                            --data_distribution $data_distribution \
                            --niid_alpha $niid_alpha \
                            --n_class_per_client $n_class_per_client \
                            --rank_range $rank_range \
                            --rank_distribution $rank_distribution \
                            --dataset_name $dataset_name \
                            --model_name $model_name \
                            --output_dir $output_dir \
                            --num_train_epochs $num_train_epochs \
                            --per_device_train_batch_size $per_device_train_batch_size \
                            --per_device_eval_batch_size $per_device_eval_batch_size \
                            --learning_rate $learning_rate \
                            --bf16 True \
                            --seed $seed

                        if [ $? -ne 0 ]; then
                            echo "❌ Task $current_task failed!"
                            exit 1
                        fi

                        echo "✅ Task $current_task completed!"
                        echo ""
                    done
                done
            done
        done
    done
done

echo "=========================================="
echo "🎉 All $total_tasks tasks completed!"
echo "=========================================="