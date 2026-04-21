# Audio Visualization with Circular Logo

A professional audio visualization tool that generates stunning circular audio visualizations with a custom logo at the center. Features CAVA-like smoothness, cinematic audio-reactive backgrounds, and highly compressed video output.

## Features

- 🎵 **CAVA-like Smoothness**: Exponential frequency smoothing for fluid animations
- 🎨 **Cinematic Frosted Aura Background**: Logo-derived blurred background with audio-reactive pulsing on bass frequencies
- ⭕ **Circular Audio Bars**: 64 frequency bands radiating from the center logo with dynamic colors
- 🔊 **Audio-Reactive Effects**: Background brightness pulses with low-frequency content
- 📹 **High-Quality Video**: 60 FPS smooth animations with professional compression
- 💾 **Small File Size**: Optimized video encoding (~50-70% smaller than uncompressed)
- 🎯 **Perfect Adjacency**: Audio bars perfectly aligned and adjacent to the circular logo

## Requirements

### System Dependencies

- **FFmpeg**: Required for audio merging and video compression
  - Ubuntu/Debian: `sudo apt-get install ffmpeg`
  - macOS: `brew install ffmpeg`
  - Windows: Download from https://ffmpeg.org/download.html

### Python Dependencies

See `requirements.txt` for detailed versions. Install with:

```bash
pip install -r requirements.txt
```

**Core Libraries:**
- `numpy` - Numerical array operations
- `opencv-python` - Video and image processing
- `scipy` - Scientific computing (signal processing)
- `librosa` - Audio analysis and feature extraction

## Installation

1. **Clone or download this project**

2. **Create a virtual environment (recommended)**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install FFmpeg** (see System Dependencies above)

## Usage

### Basic Usage

```bash
python audio_viz_logo.py <audio_file> <logo_file> [output_file] [fps]
```

**Arguments:**
- `audio_file` (required): Path to your audio file (MP3, WAV, etc.)
- `logo_file` (required): Path to your logo image (PNG, JPG, etc.)
- `output_file` (optional): Output video path (default: `output.mp4`)
- `fps` (optional): Frames per second (default: `60`)

### Examples

```bash
# Basic usage with defaults
python audio_viz_logo.py song.mp3 my_logo.png

# Custom output file and FPS
python audio_viz_logo.py song.mp3 logo.png my_visualization.mp4 60

# High-quality 4K at 60 FPS (will take longer)
python audio_viz_logo.py song.mp3 logo.png output_4k.mp4 60
```

### Using the Class Directly

```python
from audio_viz_logo import AudioVisualizerWithLogo

# Create visualizer instance
viz = AudioVisualizerWithLogo(
    audio_path="song.mp3",
    logo_path="logo.png",
    output_path="output.mp4",
    fps=60,
    resolution=(1280, 720)
)

# Generate the video
viz.generate_video()

# Add audio and compress
viz.add_audio_to_video()
```

## How It Works

### 1. Audio Processing
- Loads audio using `librosa` at 22,050 Hz sample rate
- Computes Short-Time Fourier Transform (STFT) with 2048-point windows
- Converts to Mel-scale spectrogram (64 frequency bins)
- Normalizes frequency values to 0-1 range

### 2. Frequency Smoothing
- Applies exponential smoothing (cava-like gravity effect)
- Prevents jittery animations by blending current and previous frames
- Smoothing factor: 0.2 (adjustable in code)

### 3. Visual Elements

**Background:**
- Takes your logo colors and creates a massive blurred version
- Applies triple-pass Gaussian blur for frosted glass effect
- Adds dark vignette around edges for focus
- **Audio-Reactive**: Brightness pulses with bass frequencies (0-2 kHz)

**Audio Bars:**
- 64 bars radiating from center logo
- Length: Based on frequency magnitude (0-180 pixels)
- Color: Hue cycles through spectrum, saturation/brightness tied to volume
- Glow effect on bars exceeding 30% intensity
- Static (non-rotating) for cleaner look

**Central Logo:**
- Perfectly circular mask with anti-aliased edges
- Gaussian blur applied to edges for smoothness
- Centered with alpha blending for transparency

### 4. Video Output
- Resolution: 1280x720 (full HD)
- Codec: H.264 (libx264)
- Quality: CRF 26 (balanced quality/size)
- Audio: AAC encoded
- Final file size: ~50-70 MB for 3-5 minute songs

## Configuration

Edit these values in the code to customize:

```python
# In AudioVisualizerWithLogo.__init__()
self.logo_radius = int(min(self.width, self.height) * 0.25)  # Logo size
self.freq_smoothing = 0.2  # Smoothing amount (0.0 = no smoothing, 1.0 = max)

# In generate_video()
bass_intensity = np.mean(frequencies[:8])  # Number of bass bins (0-7 = lowest frequencies)
pulse_mult = 1.0 + (bass_intensity * 0.7)  # Background pulse intensity

# In draw_circular_visualization()
bar_length = freq * 180 + 3  # Max bar length in pixels
```

## Performance Tips

- **Slower Generation?** Reduce FPS (e.g., `fps=30`) or resolution (e.g., `(960, 540)`)
- **Better Quality?** Use higher FPS (e.g., `fps=120`) but file size will increase
- **Smaller Files?** Increase CRF value in `add_audio_to_video()` (26→28, lower quality)
- **Faster Processing?** Use a shorter audio file or lower resolution during testing

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "FFmpeg not found" | Install FFmpeg (see System Dependencies) |
| "Logo not found" | Ensure logo file path is correct and file exists |
| "Audio file not found" | Check audio file path and format compatibility |
| Out of memory | Reduce resolution or use shorter audio file |
| Very large output file | Increase CRF value (higher = more compressed) in code |
| Bars disappear at certain times | This is normal; frequencies are quiet during those parts |

## Output Quality Settings

Adjust video compression in `add_audio_to_video()` method:

```python
# Current: Balanced (26)
'-crf', '26'  # 0=lossless, 51=worst, 26=default

# Better Quality (larger file)
'-crf', '23'  # Recommended for professional use

# Smaller File (lower quality)
'-crf', '28'  # Good for web sharing
```

## Project Structure

```
audio_viz_logo/
├── audio_viz_logo.py       # Main script
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── input.mp3               # Your audio file (place here)
├── logo.png                # Your logo (place here)
└── output.mp4              # Generated video
```

## Input Requirements

- **Audio Formats**: MP3, WAV, FLAC, OGG, M4A (anything librosa supports)
- **Logo Formats**: PNG (with transparency), JPG, BMP
- **Logo Recommendations**:
  - Square or circular aspect ratio preferred
  - Minimum size: 256x256 pixels
  - Maximum size: 2048x2048 pixels
  - PNG with transparency recommended for best results

## License

Free to use and modify.

## Contributing

Feel free to fork, modify, and improve this project!

## Support

For issues or questions, check the troubleshooting section above or review the inline code comments.

---

**Made with ❤️ for audio enthusiasts and creators**
