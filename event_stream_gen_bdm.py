import numpy as np

def generate_event_stream_bdm(
    input_signal,
    spike_amplitude,
    noise_sigma,
    k1,
    k2,
    sampling_rate=24000.0,
    bin_width=1,
    timer_window=1e-3,
    calculate_cr=False,
    a=0.3,
):
    input_signal = np.asarray(input_signal).squeeze()
    if input_signal.ndim != 1:
        raise ValueError("input_signal must be a 1D array")

    small_threshold = spike_amplitude * k2
    big_threshold = max(small_threshold, a + k1 * noise_sigma)
    small_ratio = small_threshold / spike_amplitude
    big_ratio = big_threshold / spike_amplitude

    length_of_signal = input_signal.shape[0]
    timer_length = max(1, int(timer_window * sampling_rate))
    timer_states = np.zeros(length_of_signal, dtype=np.uint8)

    last_reset_voltage = 0.0
    event_stream = []

    for bin_start in range(0, length_of_signal - bin_width + 1, bin_width):
        total_on = 0.0
        total_off = 0.0

        for offset, sample in enumerate(input_signal[bin_start:bin_start + bin_width]):
            sample_idx = bin_start + offset
            in_burst = timer_states[sample_idx] != 0

            if in_burst:
                on_threshold = small_threshold
                off_threshold = -small_threshold
                scale = small_ratio
            else:
                on_threshold = big_threshold
                off_threshold = -big_threshold
                scale = big_ratio

            delta = sample - last_reset_voltage

            if delta > on_threshold:
                pulses = np.floor(delta / on_threshold)
                last_reset_voltage += pulses * on_threshold
                total_on += pulses * scale

                if not in_burst:
                    burst_start = sample_idx + 1
                    burst_end = min(length_of_signal, burst_start + timer_length)
                    timer_states[burst_start:burst_end] = 1

            elif delta < off_threshold:
                pulses = np.floor(delta / off_threshold)
                last_reset_voltage += pulses * off_threshold
                total_off += pulses * scale

                if not in_burst:
                    burst_start = sample_idx + 1
                    burst_end = min(length_of_signal, burst_start + timer_length)
                    timer_states[burst_start:burst_end] = 1

        if total_on + total_off > 0:
            event_stream.append([bin_start, total_on, total_off])

    if event_stream:
        event_stream = np.asarray(event_stream, dtype=float)
    else:
        event_stream = np.empty((0, 3), dtype=float)

    if calculate_cr:
        numchan = 10000
        tdr_dual_apm = max(
            1,
            event_stream.shape[0] * (np.ceil(np.log2(numchan)) + 1),
        )
        tdr_fs = input_signal.shape[0] * 12
        cr = tdr_fs / tdr_dual_apm
        return event_stream, cr

    return event_stream


# def generate_event_stream_dm(*args, **kwargs):
#     return generate_event_stream_ddm(*args, **kwargs)
