import numpy as np

from scipy.signal import lfilter, bilinear
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import TensorDataset

import os
from tqdm import tqdm

def get_threshold_reset_counts(
    input_signal, 
    last_reset_voltage, 
    off_threshold, 
    on_threshold, 
    pulse, 
    num_threshold_reset,
    max_depth=900
):
    if max_depth <= 0:
        return num_threshold_reset, last_reset_voltage
    
    if pulse == 1:
        bound = on_threshold
    else:
        bound = off_threshold
    
    num_threshold_reset += 1
    last_reset_voltage += bound

    if input_signal - last_reset_voltage > on_threshold:
        pulse = 1
        num_threshold_reset, last_reset_voltage = get_threshold_reset_counts(input_signal, last_reset_voltage, off_threshold, on_threshold, pulse, num_threshold_reset, max_depth-1)
    elif input_signal - last_reset_voltage < off_threshold:
        pulse = -1
        num_threshold_reset, last_reset_voltage = get_threshold_reset_counts(input_signal, last_reset_voltage, off_threshold, on_threshold, pulse, num_threshold_reset, max_depth-1)

    return num_threshold_reset, last_reset_voltage

def load_dataset(filepath: str, filename: str, pink_filename=None):
    complete_path = os.path.join(filepath, filename)

    raw_data = loadmat(complete_path)

    if pink_filename is None:
        signal = raw_data["data"].squeeze() # shape (seq_len)
    else:
        signal = np.load(pink_filename)
    spike_times = np.array(raw_data["spike_times"][0, 0].squeeze()) # shape (num_of_spikes)
    sampling_interval = raw_data["samplingInterval"][0, 0] * 1e-3 # convert ms to s
    sampling_rate = 1 / (sampling_interval) # 24kHz

    lo_hz = 1
    hi_hz = 5000.0    
    wL = 2 * sampling_rate * np.tan(np.pi * lo_hz / sampling_rate)
    wH = 2 * sampling_rate * np.tan(np.pi * hi_hz / sampling_rate)
    b_s = [wH, 0.0]
    a_s = [1.0, (wL + wH), wL * wH]
    b, a = bilinear(b_s, a_s, fs=sampling_rate)
    filtered_signal = lfilter(b, a, signal)	

    return signal, spike_times, sampling_interval, sampling_rate, filtered_signal

def reconstruct_signal(event_counts, spike_amplitude,if_ada_adm=False):
    if if_ada_adm:
        sig_length = np.shape(event_counts)[1]
        reconstructed_signal =  np.zeros(sig_length)
        reconstructed_signal[0] = 0
        for i in range(1, sig_length):
            current_value = reconstructed_signal[i-1]
            current_value = current_value + event_counts[0][i-1] * spike_amplitude[i-1]
            current_value = current_value - event_counts[1][i-1] * spike_amplitude[i-1]
            reconstructed_signal[i] = current_value
    else:
        sig_length = np.shape(event_counts)[1]
        reconstructed_signal =  np.zeros(sig_length)
        reconstructed_signal[0] = 0
        for i in range(1, sig_length):
            current_value = reconstructed_signal[i-1]
            current_value = current_value + event_counts[0][i-1] * spike_amplitude
            current_value = current_value - event_counts[1][i-1] * spike_amplitude
            reconstructed_signal[i] = current_value
    return reconstructed_signal

def calc_reconstruction_error(filtered_signal, reconstructed_signal, spikeTimeGT):
    data_spk = np.array([])
    reconstructed_spk = np.array([])

    for i in spikeTimeGT[spikeTimeGT < np.size(filtered_signal)]:
        evaluation_window = [i - 12, i + 48]
        reconstructed_spk_section = reconstructed_signal[evaluation_window[0]:evaluation_window[1]]

        data_spk_section = filtered_signal[evaluation_window[0] - 1:evaluation_window[1] - 1] # The reconstructed signal is delayed by 1 sample
        data_spk = np.concatenate((data_spk, data_spk_section))
        reconstructed_spk = np.concatenate((reconstructed_spk, reconstructed_spk_section))

    rmse = np.sqrt(np.mean((data_spk - reconstructed_spk)**2))
    cc = np.corrcoef(data_spk, reconstructed_spk)[0,1]

    return rmse, cc

def calculate_bic(filtered_signal, rmse, event_stream):
    ns = filtered_signal.shape[0]
    mse = rmse ** 2
    kappa = event_stream.shape[0]
    bic = ns * np.log(mse) + kappa * np.log(ns)

    return bic

def generate_spike_and_label(
    filtered_signal, 
    event_stream, 
    spike_time, 
    use_gt, 
    gt_window, 
    spd_at_factor, 
    num_channel,
    for_testing=False
):
    ON_counts = np.zeros(filtered_signal.size)
    OFF_counts = np.zeros(filtered_signal.size)
    is_spike = np.zeros(filtered_signal.size)
    event_time = event_stream[:, 0]
    ON_counts[event_time] = event_stream[:, 1]
    OFF_counts[event_time] = event_stream[:, 2]

    if (num_channel == 1):
        event_counts= ON_counts-OFF_counts
        event_counts = np.expand_dims(event_counts, 1)
    elif (num_channel == 2):
        event_counts = np.column_stack((ON_counts, OFF_counts))

    event_counts = np.transpose(event_counts)

    is_spike = np.zeros(filtered_signal.size)
    if use_gt==1:
        spike_times = spike_time + 24
        spike_times = spike_times.astype(int).flatten()
        for st in spike_times:
            is_spike[st-gt_window:st+gt_window+1] = 1
    else:
        spd_th = spd_at_factor*np.median(np.abs(filtered_signal)/0.6745)
        spd_AT = np.argwhere(np.abs(filtered_signal)>spd_th)
        is_spike[spd_AT] = 1
    is_spike = np.transpose(is_spike)

    if for_testing:
        GT_spike_times = spike_time + 24
        GT_spike_times = GT_spike_times[np.argwhere(GT_spike_times < event_counts.shape[1])[:, 0]]
        GT_spike_times = np.transpose(GT_spike_times)
    
        return event_counts, is_spike, GT_spike_times
    else:
        return event_counts, is_spike

def create_dataset(X_signal, is_spike, look_back, look_ahead):
    X, Y = [], []
    for i in range(look_back, is_spike.size-look_ahead):
        feature = np.transpose(X_signal[:, i-look_back:i+look_ahead+1])
        target = is_spike[i]
        X.append(feature)
        Y.append(target)
    X = np.array(X)
    Y = np.array(Y)
    X = torch.from_numpy(X).float()
    Y = torch.from_numpy(Y).long()

    # Get unique values and their counts
    unique_values, counts = torch.unique(Y, return_counts=True)

    # Determine the desired number of samples for each unique value
    desired_samples_per_unique = torch.min(counts) # Change this as needed

    # Initialize a list to store selected indices
    selected_indices = []

    # Iterate through unique values
    for value in unique_values:
        indices = torch.where(Y == value)[0]
        num_samples = min(desired_samples_per_unique, len(indices))
        selected_indices.extend(indices[:num_samples].tolist())

    Y = Y[selected_indices]
    X = X[selected_indices, :, :]
    
    ind = torch.randperm(Y.shape[0])
    Y = Y[ind]
    X = X[ind, :, :]
    return X, Y

def split_dataset(X_Data, Y_Data, split_ratio):
    dataset = TensorDataset(X_Data, Y_Data)

    # Separate data into two classes based on labels
    class_0_indices = (Y_Data == 0).nonzero()[:, 0]
    class_1_indices = (Y_Data == 1).nonzero()[:, 0]

    # Calculate the number of samples for each class
    num_samples_class_0 = len(class_0_indices)
    num_samples_class_1 = len(class_1_indices)

    # Calculate the number of samples for training and validation (90-10 split)
    num_train_samples_class_0 = int(split_ratio * num_samples_class_0)
    num_val_samples_class_0 = num_samples_class_0 - num_train_samples_class_0
    num_train_samples_class_1 = int(split_ratio * num_samples_class_1)
    num_val_samples_class_1 = num_samples_class_1 - num_train_samples_class_1

    # Create random splits while maintaining class balance
    train_indices_class_0, val_indices_class_0 = train_test_split(
        class_0_indices.tolist(),
        train_size=num_train_samples_class_0,
        test_size=num_val_samples_class_0,
        random_state=42  # Seed for reproducibility
    )

    train_indices_class_1, val_indices_class_1 = train_test_split(
        class_1_indices.tolist(),
        train_size=num_train_samples_class_1,
        test_size=num_val_samples_class_1,
        random_state=42  # Seed for reproducibility
    )

    # Concatenate the indices for the training and validation sets
    train_indices = train_indices_class_0 + train_indices_class_1
    val_indices = val_indices_class_0 + val_indices_class_1

    # Split the data into training and validation sets using the calculated indices
    X1 = X_Data[train_indices]
    Y1 = Y_Data[train_indices]
    X2 = X_Data[val_indices]
    Y2 = Y_Data[val_indices]

    return X1, Y1, X2, Y2

def slicing(input, step_size, step_stride=1):
    sliced_list = []
    for idx in tqdm(range(0, input.shape[1]-step_size+1,step_stride)):
        sliced_list.append(input[:,idx:idx+step_size])
    return torch.from_numpy(np.array(sliced_list, dtype=np.float32))

def get_class_predictions(predictions):
    predicted_classes = predictions.sum(0).argmax(1)
    return predicted_classes.tolist()

def calculate_SPD_metrics(GT_spike_times, predicted_spike_times, window_size,other_metric=False):
    # Initialize counters
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    matched_GT = np.zeros(predicted_spike_times.size)
    # Iterate through ground truth spike times
    for expected_time in GT_spike_times:
        # Check if any predicted spike time falls within the window around the ground truth time
        within_window = np.argwhere(np.abs(predicted_spike_times - expected_time) <= window_size)
        matched_GT[within_window] = 1
        
        if np.any(within_window):
            # true_positives += within_window.size
            true_positives = np.sum(matched_GT)
        else:
            false_negatives += 1

    # Calculate false positives
    false_positives = len(predicted_spike_times) - true_positives
    accuracy = true_positives / (true_positives+false_positives+false_negatives)
    if other_metric:
        # Calculate sensitivity, FDR, and accuracy
        sensitivity = true_positives / (true_positives + false_negatives)
        if true_positives + false_positives > 0:
            fdr = false_positives / (true_positives + false_positives)
        else:
            fdr = 0  # Handle division by zero
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) != 0 else 0
        recall = true_positives / (true_positives + false_negatives)
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall)!=0 else 0
        return sensitivity, fdr, accuracy,f1_score
    else:
        return accuracy

def print_batch_accuracy(data, targets, model, train=False):
    output = model(data)
    idx = output.sum(dim=0).argmax(1)
    acc = np.mean((targets == idx).cpu().numpy())

    if train:
        print(f"Train set accuracy for a single minibatch: {acc*100:.2f}%")
    else:
        print(f"Test set accuracy for a single minibatch: {acc*100:.2f}%")

def train_printer(
    data, 
    targets, 
    epoch,
    counter,
    loss_hist, 
    test_loss_hist, 
    test_data, 
    test_targets,
    model
):
    print(f"Epoch {epoch}")
    print(f"Train Set Loss: {loss_hist[counter]:.2f}")
    print(f"Test Set Loss: {test_loss_hist[counter]:.2f}")
    print_batch_accuracy(data, targets, model, train=True)
    print_batch_accuracy(test_data, test_targets, model, train=False)
    print("\n")
