"""SNS audio classification package (Speech / Music / Noise)."""

SR = 16_000            # working sample rate in Hz (everything is resampled to this)
CLIP_SECONDS = 3.0     # length of one classification example
CLIP_SAMPLES = int(SR * CLIP_SECONDS)
CLASSES = ("speech", "music", "noise")   # label ids 0, 1, 2
FRAME_MS = 25          # default analysis frame for time-domain / MFCC features
HOP_MS = 10            # default hop
