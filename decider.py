"""Turns per-frame probabilities into the one image to show."""

from collections import deque

import numpy as np

import config

DEFAULT = "default"


class Decider:
    """Smooth, threshold, then require a few agreeing frames before switching.

    web/catmeme.js has the same class for the browser; tests/ replays one
    sequence through both.
    """

    def __init__(self, classes):
        self.classes = classes
        self.history = deque(maxlen=config.SMOOTH_WINDOW)
        self.smoothed = None
        self.shown = self.candidate = DEFAULT
        self.streak = 0

    def update(self, probs):
        """probs is (n_classes,), or None when no face was found."""
        if probs is None:
            self.history.clear()
            self.smoothed, label = None, DEFAULT
        else:
            self.history.append(probs)
            self.smoothed = np.mean(self.history, axis=0)
            top = int(self.smoothed.argmax())
            label = self.classes[top]
            if self.smoothed[top] < config.CONF_THRESHOLD or label == config.OTHER_CLASS:
                label = DEFAULT
        if label == self.candidate:
            self.streak += 1
        else:
            self.candidate, self.streak = label, 1
        if self.streak >= config.HOLD_FRAMES:
            self.shown = self.candidate
        return self.shown
