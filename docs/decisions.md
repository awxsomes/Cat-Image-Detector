# Decision log

Newest last. Numbers come from `reports/`, except in 7, which is from a run before the option was removed.

1. **Kept the original model, data and default.** `expression_model.pt` and `data/samples.csv` are unchanged, and `run.py` still loads the original. The new model is `web/model.json`.
2. **Report without early stopping.** `train.py` picks its best epoch on the same recordings it reports. `evaluate.py` trains for a fixed 40 epochs and repeats 10 splits.
3. **Glued short fragments to their neighbours.** Sessions 0, 1, 2 and 31 have 1 to 8 frames and look like restarted bursts.
4. **Excluded recording 33.** It is labelled `shocked`, but jawOpen never passes 0.014 in 117 frames, where every other `shocked` recording sits near 0.6. Found because models trained on *all* the data did far worse on `demo.mp4` than the shipped one, whose random split happened to hold it out. Excluded rather than relabelled, since the picture itself is gone.
5. **Added HaGRID as augmentation only.** It never enters the webcam score. It does not raise that score, and it fixes behaviour around hands.
6. **Rejected logistic regression.** 5 KB instead of 129 KB, but about 0.02 lower macro F1, losing 9 or 10 of 10 splits. Size does not matter next to 23 MB of MediaPipe.
7. **Rejected a floor on feature spread.** Five blendshapes barely move (std near 1e-6), so normalising amplifies noise. A 0.01 floor changed nothing measurable (-0.004 ± 0.006), so it was removed.
8. **Hand-written inference, no ONNX or TensorFlow.js.** Every model folds into a few dense layers, which is about 20 lines of JavaScript.
9. **MediaPipe 0.10.35 in the browser, though Python uses 1.0.1.** From 1.0 the web library posts usage metrics to Google from each visitor. 0.10.35 does not, and parity tests show it matches Python.
10. **GPU by default, CPU as fallback.** 34 ms a frame against 86 ms. On webcam video both pick Python's class on 377 of 380 frames. On single cold photos the GPU is less exact (70 of 74), which settles once tracking starts.
11. **Self-hosted the 23 MB bundle on the website.** No third-party request, pinned versions, loaded only after the visitor clicks.
12. **One implementation.** The website holds a generated copy with checksums. `build_web.py --check` fails if someone edits it.
