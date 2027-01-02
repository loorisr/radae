# RADE V3 (experimental)

A prototype of a successor to RADE V2, aimed at lower SNRs, worse channels, and a narrower signal, for the same 40 ms frame.  It is not compatible with V2 over the air, and the waveform and weights may change.

It has only been tested with simulated channels.  It has not been tested on air.

**[Listen to samples](https://loorisr.github.io/radae/)** of V2 and V3 in eight languages.

# What is different

| | V2 | V3 |
|---|---|---|
| OFDM symbol (including cyclic prefix) | 20 ms | 40 ms |
| Cyclic prefix | 4 ms, 20% | 4 ms, 10% |
| Carriers, spacing | 14, 62.5 Hz | 28, 27.8 Hz |
| Carrier bandwidth (Nc x spacing) | 875 Hz | 778 Hz |
| Frame | 40 ms, 2 symbols | 40 ms, 1 symbol |
| Training channel | one MPP like channel | AWGN, and two paths with 0-4 ms delay and 0.1-2 Hz Doppler |
| Peak limiter | no | clip and filter, also in the training loop |
| Frame sync | ML network | not needed |
| Carrier ambiguity | `wrong_k` logic | small network, runs all the time |

The core encoder and decoder are the same networks as V2, with the same number of weights.

1. **Longer symbols.** The cyclic prefix carries no speech.  With 40 ms symbols it is 10% of the signal rather than 20%, which makes the signal 11% narrower.
2. **Varied channels.** V2 was trained on a single channel, and at a noise level about 4 dB lower than the same Eb/No gives at inference, as training is at rate Rs and inference at rate Fs.  V3 is trained at rate Fs, with the noise set by the peak power to noise ratio, and a different channel for each sequence.
3. **Peak limiter.** HF transmitters are peak power limited, so a lower PAPR is more average power.  The encoder learns to work with the limiter.

# Results

Loss (lower is better) against the ratio of *peak* power to noise in 3 kHz (PNR), so models are compared with the same transmitter peak power.

Complete receivers, `tx2.py`/`rx2.py` against V3, with the same speech, fading and noise.  6 runs of 20 seconds for each point, the percentage decoded (V2, V3) includes the time to acquire:

| Channel | PNR (dB) | V2 loss | V3 loss | Decoded |
|---|---|---|---|---|
| AWGN | -2 | 0.397 | **0.229** | 96%, 96% |
| AWGN | 0 | 0.293 | **0.187** | 97%, 97% |
| AWGN | 5 | 0.163 | **0.131** | 98%, 98% |
| AWGN | 15 | 0.096 | 0.098 | 98%, 98% |
| MPG | 3 | 0.385 | **0.245** | 89%, 91% |
| MPP | 2 | 0.357 | **0.238** | 97%, 96% |
| MPP | 8 | 0.183 | **0.153** | 98%, 97% |
| MPD | 5 | 1.516 | **0.240** | 95%, 94% |

Perfect sync, 256 sequences of 10 seconds, from `evaluate_v3.py --peak`.  V2 then V3 in each cell:

| PNR (dB) | -4 | -2 | 0 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|---|
| AWGN | 0.501, 0.257 | 0.353, 0.203 | 0.258, 0.164 | 0.196, 0.137 | 0.138, 0.110 | 0.092, 0.088 | 0.068, 0.078 |
| MPG | 0.987, 0.501 | 0.692, 0.382 | 0.491, 0.295 | 0.363, 0.233 | 0.241, 0.171 | 0.140, 0.117 | 0.088, 0.087 |
| MPP | 0.825, 0.422 | 0.572, 0.318 | 0.408, 0.247 | 0.299, 0.199 | 0.202, 0.152 | 0.128, 0.113 | 0.090, 0.094 |
| MPD | 2.048, 0.504 | 1.644, 0.372 | 1.367, 0.284 | 1.168, 0.226 | 0.981, 0.175 | 0.838, 0.136 | 0.783, 0.118 |

* On AWGN and MPP, V3 has the same loss as V2 with 3 to 4 dB less peak power at low SNRs.  About 1.7 dB of this is the lower PAPR (1.7 dB rather than 3.4 dB).
* V2 was not trained for MPD channels, so the difference there is large.
* At a PNR of 20 dB V3 is a little worse than V2 on AWGN and MPP.

**Where the gain comes from.** Mostly from the training channels and the limiter, and not from the longer symbols.  Trained from the V2 weights for the same 5000 steps, the V2 waveform and V3 are equal on AWGN, MPG and MPP at low SNRs, the V2 waveform is better at high SNRs, and V3 is better on MPD (0.35 against 0.41 at 0 dB).  The longer symbols make the signal narrower for about the same performance.  `v3/model.pth` was trained for a further 40000 steps, and the V2 waveform was not, so we don't know how much it would gain from longer training.

**Other languages.** V3 was only trained on English.  One minute of speech in each language from the [FLEURS](https://huggingface.co/datasets/google/fleurs) test set, complete receivers, V2 then V3 in each cell:

| | AWGN 15 dB | AWGN -2 dB | MPP 2 dB | MPD 5 dB |
|---|---|---|---|---|
| English | 0.07, 0.08 | 0.32, 0.18 | 0.27, 0.17 | 0.91, 0.18 |
| French | 0.07, 0.09 | 0.31, 0.20 | 0.26, 0.20 | 0.98, 0.20 |
| German | 0.06, 0.06 | 0.24, 0.13 | 0.22, 0.12 | 0.73, 0.11 |
| Spanish | 0.06, 0.07 | 0.27, 0.17 | 0.27, 0.16 | 0.82, 0.16 |
| Russian | 0.08, 0.08 | 0.31, 0.17 | 0.28, 0.18 | 0.91, 0.17 |
| Arabic | 0.07, 0.08 | 0.29, 0.19 | 0.30, 0.19 | 1.05, 0.18 |
| Mandarin | 0.08, 0.08 | 0.29, 0.17 | 0.26, 0.17 | 0.77, 0.16 |
| Japanese | 0.08, 0.11 | 0.30, 0.19 | 0.26, 0.19 | 0.74, 0.19 |

# Retraining V2

The V2 waveform can be trained in the same way, and **works with the existing V2 receiver and frame sync network**, only the weights change.  Both ends need the new weights, so it would be a new mode.  After only 5000 steps (13 minutes), complete receivers, same test as above:

| Channel | PNR (dB) | V2 | V2, options below | V2 retrained, options below | V3 |
|---|---|---|---|---|---|
| AWGN | -2 | 0.397 | 0.322 | 0.268 | 0.229 |
| AWGN | 0 | 0.293 | 0.251 | 0.220 | 0.187 |
| AWGN | 5 | 0.163 | 0.154 | 0.150 | 0.131 |
| AWGN | 15 | 0.096 | 0.100 | 0.099 | 0.098 |
| MPG | 3 | 0.385 | 0.370 | 0.264 | 0.245 |
| MPP | 2 | 0.357 | 0.307 | 0.264 | 0.238 |
| MPP | 8 | 0.183 | 0.177 | 0.177 | 0.153 |
| MPD | 5 | 1.516 | 1.356 | 0.365 | 0.240 |

The retrained weights need the limiter at the transmitter (`--tx_clip 1.0`), without it they are worse than the original weights on AWGN and MPP.  They are in `v2_retrained/model.pth`, for comparison with V3 rather than as a replacement for V2, as they were only trained for 5000 steps.  Use them in place of the V2 checkpoint in both `tx2.py` and `rx2.py`.  `export_v2_checkpoint.py` shows how they were made.

# Receiver

`radae_v3.py` has a streaming transmitter and receiver, and `tx3.py`/`rx3.py` are command line versions.

* The cyclic prefix gives the symbol timing, and the frequency offset modulo 27.8 Hz.
* `radae/align_v3.py` finds the remaining integer number of carriers, up to +/-90 Hz.  It is also what rejects false acquisitions: it has no preference on noise, or when the timing is on the sidelobe that the signal has 88 samples before the correct timing.
* Without speech the encoder sends almost the same symbol again and again, so there are several timings that look right, and little to learn from each symbol.  The receiver tests up to 5 timings at once, and gives repeated symbols less weight.
* Carriers much stronger than the median are nulled, they have interference on them.  This only looks at symbols that change.
* The cyclic prefix is averaged with the samples it is a copy of when the SNR estimate is below 2 dB.
* End of over is four known symbols, detected by the sparse impulse response of the channel.
* The SNR estimate uses the noise on the unused carriers either side of the signal.  It reads about 3 dB low on MPP and MPD channels, and saturates at about 14 dB.

# Using it

```
lpcnet_demo -features speech.s16 features_in.f32
python3 tx3.py v3/model.pth features_in.f32 tx.c64
python3 rx3.py v3/model.pth tx.c64 features_out.f32
lpcnet_demo -fargan-synthesis features_out.f32 speech_out.s16
```

To add a simulated channel, with the SNR in a 3 kHz noise bandwidth:

```
python3 test/v3_spot.py v3/model.pth features_in.f32 --chan mpp --snr 0 --freq_offset 30 --verbose
```

# Training

```
python3 prepare_features_v3.py path/to/speech train.npy --jobs 8
python3 train_v3.py train.npy v3_start --steps 5000 --batch-size 256 --lr 0.0015 \
        --initial-checkpoint 250725/checkpoints/checkpoint_epoch_200.pth
python3 train_v3.py train.npy v3 --steps 40000 --batch-size 256 --lr 0.0015 --pnr -4 20 --seed 2 \
        --initial-checkpoint v3_start/model.pth
python3 train_align_v3.py train.npy v3/model.pth --lpcnet_demo build/src/lpcnet_demo
python3 evaluate_v3.py test.npy 250725/checkpoints/checkpoint_epoch_200.pth v3/model.pth --peak
```

This is how `v3/model.pth` was made, from the 100 hours of LibriSpeech train-clean-100.  The two training runs took about 2 hours on a GeForce RTX 5060.  The test features are from LibriSpeech dev-clean, which has different speakers.

`--symbol_period 0.02` trains the V2 waveform in the same way, and `--latent_dim 44` a 22 carrier, 611 Hz wide version of V3.  The narrower version has not been trained or tested.

# V2 options

Two parts of this work also help V2, without a new model.  Both are off by default, and either end can use them without the other:

* `tx2.py --tx_clip 0.8`, peak limiter at the transmitter.
* `rx2.py --cp_combine`, average the cyclic prefix at low SNR.

The "V2, options below" column above is with both, at the same peak power.  They help below a PNR of about 5 dB.  At high SNRs the limiter costs a little, 0.160 against 0.148 without noise.

# Limitations

* Simulated channels only.  No on air tests, and no listening or speech recognition tests: the results above are all the feature loss used for training.
* Trained on about 100 hours of read English speech, from one corpus, with few pauses.  Noisy microphones have not been tested.
* Acquisition takes 0.4 s on average on AWGN at a SNR of 7 dB, 0.6 to 0.9 s on MPP and MPD channels, and occasionally up to 4 s.
* False locks: 1 of 1000 simulated overs locked to the wrong timing.  The receiver is designed to correct this.  After 3 s without speech, the timing and frequency were right when the speech started in 87 to 98% of overs, and 0.01 to 0.17 s of speech was lost on average.
* No false acquisitions in one hour of simulated noise.  Real HF noise and interference may be different.
* An interfering carrier 9 dB below the signal already increases the loss a lot (0.28 against 0.09 on one sample).  With one as strong as the signal the receiver may not sync, or may decode badly.  For comparison, V2 loses most of the signal with one 2 dB below.
* The end of over is detected 97-100% of the time, but about 84% at SNRs of -3 dB on fading channels.  If it is missed the receiver runs on for about 2 s.
* Python only, there is no C port.
