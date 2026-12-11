"""CS232 - Multimodal Auto Video Highlight Generator.

Pipeline: audio features (RMS, spectral flux, high-frequency ratio)
        + video features (optical flow motion, HSV-histogram shot boundaries)
        -> multimodal fusion score S(t) -> segment selection -> FFmpeg cut & concat.
"""

__version__ = "1.0.0"
