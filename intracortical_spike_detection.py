import random
import copy
import argparse
from tqdm import tqdm
from datetime import datetime
import json
import joblib

from matplotlib import pyplot as plt
import numpy as np

import torch
import torch.optim as optim
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader

from snntorch import functional as SF

from model import SNNSPD, SNN_test
from utils import (
    load_dataset,
    generate_spike_and_label, 
    create_dataset, 
    split_dataset, 
    reconstruct_signal,
    calc_reconstruction_error,
    calculate_bic,
    train_printer,
    slicing,
    get_class_predictions,
    calculate_SPD_metrics
)

from event_stream_gen_dm import generate_event_stream_dm
from event_stream_gen_bdm import generate_event_stream_bdm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BIC Analysis")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed") # 1337, 5673, 1234
    parser.add_argument("--use_pink", type=bool, default=False, help="Use original or Pink noise version")
    parser.add_argument("--filepath", type=str, default="./Simulator_Data", help="File path for the dataset")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for training") # original is 32
    parser.add_argument("--threshold", type=float, default=0.1, help="Threshold for event generation")
    parser.add_argument("--encoder", type=str, default="dm", help="ASC Encoder type: dm or ddm")
    
    args = parser.parse_args()

    SEED = args.seed
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True

    current_time = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

    if args.use_pink:
        output_json_file = f"training_log_pink_files_{current_time}_{args.threshold}.json"
    else:
        output_json_file = f"training_log_original_files_{current_time}_{args.threshold}.json"
    results = {}
    # thresholds = np.arange(0.1, 0.9, 0.1)
    threshold = np.array([args.threshold])
    difficulty = ["Difficult1", "Difficult2", "Easy1", "Easy2"]
    gt_noise_level = "005"
    spike_amp = 1.0
    noise_sigma_dict = {
        '005': 0.05,
        '01': 0.1,
        '015': 0.15,
        '02': 0.2,
        '035': 0.35,
    }
    cdm_noise_sigma_dict = {
        '005': 0.35,
        '01':  0.40,
        '015': 0.45,
        '02':  0.50
    }
    look_back = 23
    look_ahead = 23
    beta = 0.5

    num_channel = 1  # ON/OFF 2channel or ON-OFF 1channel
    num_input = 24
    num_hidden = [16, 2]
    reset = 'none'

    spd_at_factor = 4
    use_gt = 1
    gt_window = 3 # original is 3, new is 1

    evst = {}

    ############## Train on all 16 files for threshold=0.1
    all_training_samples, all_training_labels = [], []
    all_validation_samples, all_validation_labels = [], []
    for d in difficulty:
        if args.use_pink:
            noise_level = ["01", "015", "02"]
        else:
            noise_level = ["005", "01", "015", "02"]

        for n in noise_level:
            filepath = args.filepath
            if args.use_pink:
                filename = f"C_{d}_noise{gt_noise_level}.mat"
                pink_filename = f"{filepath}/C_{d}_noise{n}_pink_noise.npy"
            else:
                filename = f"C_{d}_noise{n}.mat"
                pink_filename = None

            signal, spike_time, sampling_interval, sampling_rate, filtered_signal = load_dataset(filepath, filename, pink_filename=pink_filename)

            if args.encoder == "dm":
                on_threshold = threshold
                off_threshold = -threshold
                event_stream, cr = generate_event_stream_dm(filtered_signal, on_threshold, off_threshold, calculate_cr=True) # Shape (Num of events, 3)
            elif args.encoder == "bdm":
                event_stream, cr = generate_event_stream_bdm(filtered_signal, spike_amp, noise_sigma_dict[n], k1=0.5, k2=args.threshold, calculate_cr=True) # Shape (Num of events, 3)
            else:
                raise ValueError("Invalid encoder type. Use 'dm' or 'bdm'.")

            event_count, is_spike = generate_spike_and_label(filtered_signal, event_stream, spike_time, use_gt, gt_window, spd_at_factor, num_channel)

            # use 80% of the data for training, 20% for streaming test
            num_of_spikes = spike_time.shape[0]
            split_num = int(num_of_spikes * 0.8)
            training_event_count = event_count[:, :spike_time[split_num] + 20]
            training_is_spike = is_spike[:spike_time[split_num] + 20]

            # # Calculate RMSE Error
            event_count_rmse, _ = generate_spike_and_label(filtered_signal, event_stream, spike_time, use_gt, gt_window, spd_at_factor, num_channel=2)
            if args.encoder == "ddm":
                recon_signal = reconstruct_signal(event_count_rmse, spike_amp)
            else:
                recon_signal = reconstruct_signal(event_count_rmse, threshold)
            rmse, cc = calc_reconstruction_error(filtered_signal, recon_signal, spike_time)
            bic = calculate_bic(filtered_signal, rmse, event_stream)

            X, Y = create_dataset(training_event_count, training_is_spike, look_back, look_ahead)
            train_test_split_ratio = 0.7
            X_train, Y_train, X_temp, Y_temp = split_dataset(X, Y, train_test_split_ratio)
            test_validation_split_ratio = 0.5
            X_val, Y_val, X_test, Y_test = split_dataset(X_temp, Y_temp, test_validation_split_ratio)

            all_training_samples.append(X_train)
            all_training_labels.append(Y_train)
            all_validation_samples.append(X_val)
            all_validation_labels.append(Y_val)

            if threshold.item() not in results:
                results[threshold.item()] = {}

            results[threshold.item()][filename] = {}
            results[threshold.item()][filename]["CR"] = cr
            results[threshold.item()][filename]["RMSE"] = rmse
            results[threshold.item()][filename]["BIC"] = bic

    all_training_samples = torch.concat(all_training_samples, axis=0)
    all_training_labels = torch.concat(all_training_labels)
    all_validation_samples = torch.concat(all_validation_samples, axis=0)
    all_validation_labels = torch.concat(all_validation_labels)

    batch_size = args.batch_size

    train_loader = DataLoader(TensorDataset(all_training_samples, all_training_labels),
                            shuffle=True,
                            batch_size=batch_size)
    validation_loader = DataLoader(TensorDataset(all_validation_samples, all_validation_labels),
                            shuffle=False,
                            batch_size=batch_size)
    #         test_loader = DataLoader(TensorDataset(X_test, Y_test),
    #                                 shuffle=False,
    #                                 batch_size=batch_size)
            
    model = SNNSPD(num_channel, num_input, num_hidden, beta, reset).to(device)
    best_model = SNNSPD(num_channel, num_input, num_hidden, beta, reset).to(device)

    optimizer = optim.Adam(model.parameters(), lr=5e-4, betas=(0.9, 0.999))
    criterion = SF.ce_count_loss()

    num_epochs = 10

    best_loss = 100
    counter = 0
    dtype = torch.float

    ################################################
    #
    # Training loop
    #
    ################################################
    train_loss_hist = []
    valid_loss_hist = []
    for epoch in tqdm(range(num_epochs)):
        batch_count = 0

        # Minibatch training loop
        avg_train_loss = 0.0
        for data, targets in train_loader:
            data = data.to(device)
            targets = targets.to(device)

            # forward pass
            model.train()
            spk_rec = model(data)

            # initialize the loss & sum over time
            loss_val = criterion(spk_rec, targets)

            # Gradient calculation + weight update
            optimizer.zero_grad()
            loss_val.backward()
            optimizer.step()
            
            avg_train_loss += loss_val.item()
            batch_count += 1

        # Store loss history for future plotting
        train_loss_hist.append(avg_train_loss/batch_count)

        # Valid set
        with torch.no_grad():
            model.eval()
            batch_count = 0
            avg_valid_loss = 0.
            correct_samples, total_samples = 0, 0
            
            for valid_data, valid_targets in validation_loader:
                valid_data = valid_data.to(device)
                valid_targets = valid_targets.to(device)

                # Valid set forward pass
                valid_spk = model(valid_data)

                # valid set loss
                valid_loss = criterion(valid_spk, valid_targets)
                avg_valid_loss += valid_loss.item()
                batch_count += 1

                idx = valid_spk.sum(0).argmax(1)
                correct_samples += (idx == valid_targets).sum().item()
                total_samples += valid_targets.shape[0]
            
            valid_loss_hist.append(avg_valid_loss/batch_count)
        
            if (best_loss > avg_valid_loss):
                best_loss = avg_valid_loss
                best_model = copy.deepcopy(model)
            print(f"Epoch {epoch}/{num_epochs}, Train Loss: {avg_train_loss/batch_count:.4f}, Valid Loss: {avg_valid_loss/batch_count:.4f}, Valid Accuracy: {correct_samples/total_samples:.4f}")

            # # Print train/test loss/accuracy
            # train_printer(
            #     X_train.to(device),
            #     Y_train.to(device),
            #     epoch,
            #     counter,
            #     train_loss_hist,
            #     valid_loss_hist,
            #     X_val.to(device),
            #     Y_val.to(device),
            #     model,
            # )
        
        counter += 1
    model_name = f"SNN-Stream_all_files_weights_{args.threshold}_{args.encoder}.pth"
    torch.save(best_model.state_dict(), model_name)

    ################################################
    #
    # Testing loop
    #
    ################################################
    all_data_label = dict()
    for d in difficulty:
        if args.use_pink:
            noise_level = ["01", "015", "02"]
        else:
            noise_level = ["005", "01", "015", "02"]

        for n in noise_level:
            filepath = args.filepath
            if args.use_pink:
                filename = f"C_{d}_noise{gt_noise_level}.mat"
                pink_filename = f"{filepath}/C_{d}_noise{n}_pink_noise.npy"
            else:
                filename = f"C_{d}_noise{n}.mat"
                pink_filename = None

            signal, spike_time, sampling_interval, sampling_rate, filtered_signal = load_dataset(filepath, filename, pink_filename=pink_filename)

            if args.encoder == "dm":
                on_threshold = threshold
                off_threshold = -threshold
                event_stream, cr = generate_event_stream_dm(filtered_signal, on_threshold, off_threshold, calculate_cr=True) # Shape (Num of events, 3)
            elif args.encoder == "ddm":
                event_stream, cr = generate_event_stream_bdm(filtered_signal, spike_amp, noise_sigma_dict[n], k1=0.5, k2=args.threshold, calculate_cr=True) # Shape (Num of events, 3)
            else:
                raise ValueError("Invalid encoder type. Use 'dm' or 'ddm'.")

            event_count, is_spike = generate_spike_and_label(filtered_signal, event_stream, spike_time, use_gt, gt_window, spd_at_factor, num_channel)

            # use 80% of the data for training, 20% for streaming test
            num_of_spikes = spike_time.shape[0]
            split_num = int(num_of_spikes * 0.8)
            training_event_count = event_count[:, :spike_time[split_num] + 20]
            training_is_spike = is_spike[:spike_time[split_num] + 20]

            event_counts, is_spike, GT_spike_times = generate_spike_and_label(filtered_signal, event_stream, spike_time, use_gt, gt_window, spd_at_factor, num_channel, for_testing=True)
            test_event_count = event_counts[:, spike_time[split_num] + 20:]
            GT_spike_times = GT_spike_times[split_num:]
            GT_spike_times = GT_spike_times - training_event_count.shape[1]

            if args.use_pink:
                all_data_label[pink_filename] = (test_event_count, GT_spike_times)
            else:
                all_data_label[filename] = (test_event_count, GT_spike_times)

    for filename, (data, label) in all_data_label.items():
        best_model = SNN_test(num_channel, num_input, num_hidden, beta, reset).to(device)
        best_model.load_state_dict(torch.load(model_name, weights_only=True, map_location=device))
        best_model.eval()
        best_model.to(device)

        with torch.no_grad():
            spike_train, spk1_train = best_model(torch.from_numpy(data).unsqueeze(2).float().to(device))
        spike_train = spike_train.squeeze()

        predictions = slicing(
            spike_train.unsqueeze(0).detach().cpu().numpy(), 
            look_back + look_ahead + 1 - num_input + 1, 
            1
        ).squeeze().transpose(0, 1)

        predicted_classes = get_class_predictions(predictions)
        predicted_classes = torch.Tensor(predicted_classes)

        predicted_spike_times = torch.nonzero(predicted_classes) + look_back + 1
        predicted_spike_times = predicted_spike_times.detach().cpu().numpy()

        window_size = 12
        accuracy = calculate_SPD_metrics(label.flatten(), predicted_spike_times.flatten(), window_size)

        if threshold.item() not in results:
            results[threshold.item()] = {}

        results[threshold.item()][filename] = {}
        results[threshold.item()][filename]["Accuracy"] = accuracy

    with open(output_json_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
