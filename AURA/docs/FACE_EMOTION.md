# Live facial-expression context

JERRY uses the front camera's existing frame buffer and face overlay. A CPU
worker runs the HSEmotionONNX `enet_b0_8_best_afew` weights on a cropped face
at up to four samples per second. The model is loaded once from a checksum
verified local cache, or fetched once from the upstream repository. Existing
`~/.hsemotion/` caches are reused. No face image is placed in a prompt or saved
by this feature.

The worker averages up to three recent predictions. A strong result can be
used immediately; a moderate result needs two frames and a clear lead over
the second class. The result expires after 1.5 seconds. No cue is supplied
when the camera is stale, no face is visible, several faces are visible, or
the scores are ambiguous.

At the start of a text or voice turn, JERRY adds a short observation such as
“The visible face appears angry.” to its existing reply request. The observation
is treated as uncertain and the user's words have priority. The reply model
still chooses its spoken answer and animated phone-face expression. For an
otherwise neutral incoming utterance, the visual cue can also choose the
phone's immediate thinking-time expression.

The Phone & face panel shows the live label, confidence and model inference
time. Its **Camera emotion** checkbox disables or enables this context without
turning off the camera. Set `FACE_EMOTION_ENABLED=false` in `AURA/.env` to start
with it disabled. The `face_emotion` section of AURA status reports model state,
freshness, frame count and errors.

The ONNX classifier has eight labels: anger, contempt, disgust, fear,
happiness, neutral, sadness and surprise. The phone has thirteen facial poses.
JERRY maps the detected labels to an available pose for immediate reactions;
its reply model can select any of the thirteen based on the full conversation.

On the current laptop, the direct four-thread ONNX Runtime session performed
one synthetic crop inference in about 5 ms median and 6.4 ms at the 95th
percentile across 30 calls. The preprocessing and output probabilities matched
the upstream Python package to within 0.000001 on the same crop. Earlier live
camera inference with the upstream wrapper measured about 16–19 ms while other
models were running.
These are model timings, not a promise about network or reply latency.
