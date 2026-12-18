#RGB-D Replay-Based Stopping in Aisles
Implement stopping behavior based on replayed, synthetically generated four-segment RGB-D data. 
Can replace by real world `.mcap` files for improvement for next version. 
The input consists of pre-recorded sequences rather than data from an actual vehicle or its onboard sensors.
When a person enters the stop zone within 2.5 meters in front of the vehicle, the system issues a 
`STOP_PERSON` signal across two consecutive perception frames, commanding a speed of 0. For objects like totes or pallets 
located within the aisle, the system calculates the distance in meters. If an object is within 1.0 meter, it issues a 
`STOP_DISTANCE` signal. These distances are derived from depth back-projection. Even if the process responsible for
calculating speed commands is disabled, the system continues to output `STOP_PERSON` when a person is detected. 
The safety gate logic does not rely on the output of the speed-command process.
## Data Source
Visual frames, depth data, and annotations are generated using `aisle_replay/synth.py`.
- The camera follows a pinhole model, with its optical axis tilted 27° downward from the horizontal plane. The `base_link` frame is defined with x pointing forward, y to the left, and z upward. The camera is positioned at `(0.20, 0.00, 0.55)` meters.
- Depth values ​​represent the distance along the camera's optical axis z-axis, stored as `uint16` in millimeters, and are subsequently back-projected into the `base_link` coordinate frame.
- People, totes, and pallets are represented as solid-colored rectangular cuboids. Other "distractor" objects are not labeled.
The YOLO11-seg model is fine-tuned for 40 epochs using Ultralytics' pre-trained `yolo11n-seg` weights ([v8.3.0 assets](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt)), trained on 64 synthetic images and validated on 16 synthetic images. There are three mutually independent categories: `person`, `tote`, and `pallet`. The `person` category is not grouped into `OTHER`. The fine-tuned weights are located at `aisle_replay/weights/yolo11n-seg-synth.pt`.
## Four Replay Segments
| Segment | Expected Outcome |
| --- | --- |
| `empty` | `OK` for every frame; speed is 0.6 m/s as per the rules. |
| `person` | `OK` when the person is beyond 2.5 m; `STOP_PERSON` triggered from the frame where the person's front surface reaches 2.2 m. |
| `tote` | `STOP_DISTANCE` when inside the lane with the front surface at 0.75 m; `OK` if the tote is outside the lane. |
| `pallet` | `STOP_DISTANCE` when inside the lane with the front surface at 0.80 m; `OK` if the pallet is outside the lane. |
`tote_1m` is not a behavioral segment; the front surface of the tote is fixed at 1.00 m, used for measuring distance error.
Thresholds are defined in `aisle_replay/safety/rules.yaml`: 2.5 m for a person, 1.0 m for a tote or pallet, and a lane half-width of 0.90 m.

## Perception interface

`aisle_replay/perception.py` splits perception into a segmenter (which pixels are a person, tote or pallet) and a depth source. The rule: **a model can only make the vehicle more cautious, never cancel a stop.**

| Part | Options | Notes |
| --- | --- | --- |
| Segmenter | `fixture` (ground-truth masks), `yolo` (YOLO11-seg), `sam3` (SAM 3 text prompts) | SAM 3 is 848M parameters and needs a CUDA GPU; use it offline (labelling, finding YOLO misses), not as the only real-time segmenter. |
| Depth | `sensor`, `da3` (Depth Anything 3, `DA3METRIC-LARGE`, Apache 2.0) | DA3 sees only RGB, so it is independent of the depth sensor. |
| Fusion | `--fuse sensor` (ranges from the sensor, DA3 only cross-checks) or `--fuse min` (per pixel, the nearer valid value; DA3 fills sensor holes) | Fused depth is never farther than the sensor where the sensor is valid. |

If the DA3 and sensor depths disagree (median relative error above 0.15 within 4 m), the replay outputs `STOP_SENSOR`. That threshold is a guess and must be calibrated on real data.

```bash
pip install -r requirements-dev.txt
pytest -q                                            #no weights needed; SAM 3 and DA3 are faked
python -m aisle_replay inject                        #fault table, sensor depth only
```

Real DA3 (Python 3.12; on a Mac it runs on MPS):

```bash
python3.12 -m venv .venv-da3 && . .venv-da3/bin/activate
pip install -r requirements-da3.txt
pip install --no-deps depth-anything-3==0.1.1       #its own deps pull xformers, which is optional and has no mac wheels
python -m aisle_replay inject --depth da3 --fuse min --json inject_da3.json
#if mps errors, add --depth-device cpu (about 6 s per frame on two cores)
```

SAM 3 needs a CUDA GPU and approved access to its checkpoints on Hugging Face (`requirements-sam3.txt`).

Fault table with ground-truth masks and sensor depth only (`python -m aisle_replay inject`): 5 of 8 cases miss a stop. With a stand-in depth model that returns the true depth (tests only), the three depth faults are caught and the two segmenter faults are not; those need a geometry-only fallback layer. With the stand-in reading 15% near or far, nothing changes; at 20% or more, every case stops with `STOP_SENSOR`. Real DA3 numbers on these frames have not been measured yet.
