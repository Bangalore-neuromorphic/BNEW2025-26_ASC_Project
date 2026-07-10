import numpy as np

from utils import get_threshold_reset_counts

def generate_event_stream_dm(
    input_signal, 
    on_threshold, 
    off_threshold, 
    bin_width=1, 
    calculate_cr=False
):
    # Everyone update this function
    last_reset_voltage = 0
    length_of_signal = input_signal.shape[0]

    event_stream = []
    for i in range(0, length_of_signal-bin_width+1, bin_width):
        event_queue = []
        signal_considered = input_signal[i:i+bin_width]
        num_on_pulses, num_off_pulses = [], []

        for j in range(signal_considered.shape[0]):
            num_threshold_reset = 0
            if signal_considered[j] - last_reset_voltage > on_threshold:
                pulse = 1
                num_threshold_reset, last_reset_voltage = get_threshold_reset_counts(signal_considered[j], last_reset_voltage, off_threshold, on_threshold, pulse, num_threshold_reset)
                num_on_pulses.append(num_threshold_reset)
                num_off_pulses.append(0)
            elif signal_considered[j] - last_reset_voltage < off_threshold:
                pulse = -1
                num_threshold_reset, last_reset_voltage = get_threshold_reset_counts(signal_considered[j], last_reset_voltage, off_threshold, on_threshold, pulse, num_threshold_reset)
                num_on_pulses.append(0)
                num_off_pulses.append(num_threshold_reset)
            else:
                num_on_pulses.append(0)
                num_off_pulses.append(0)
        if sum(num_on_pulses) + sum(num_off_pulses) > 0:
            event_queue.append([i, sum(num_on_pulses), sum(num_off_pulses)]) # fix indexing
        if len(event_queue) > 0:
            event_stream.append(event_queue)

    event_stream = np.array(event_stream).squeeze(axis=1)

    if calculate_cr:
        numchan = 10000
        # check for spikes
        if event_stream.shape[0] == 0:
            TDR_DUAL_APM = 1
        else:
            TDR_DUAL_APM =  event_stream.shape[0] * (np.ceil(np.log2(numchan)) + 1 )
        
        TDR_FS = input_signal.shape[0] * 12
        CR = TDR_FS / TDR_DUAL_APM

        return event_stream, CR
    else:
        return event_stream
