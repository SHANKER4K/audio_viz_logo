#!/usr/bin/env python3
"""
Audio Visualization with Circular Logo - CAVA-LIKE SMOOTHNESS
Generates a video with ultra-smooth circular audio visualization
Features: Real-time style smoothing, interpolated frames, better frequency binning
"""

import numpy as np
import cv2
from scipy import signal
import librosa
import os
import subprocess
from pathlib import Path

class AudioVisualizerWithLogo:
    def __init__(self, audio_path, logo_path, output_path="output.mp4", fps=60, resolution=(1280, 720)):
        """
        Initialize the visualizer with cava-like smoothing
        """
        self.audio_path = audio_path
        self.logo_path = logo_path
        self.output_path = output_path
        self.fps = fps
        self.width, self.height = resolution
        self.center_x = self.width // 2
        self.center_y = self.height // 2
        
        # The exact radius of the central logo. Bars will be adjacent to this.
        self.logo_radius = int(min(self.width, self.height) * 0.25) # ~180px for 720p
        
        # Load audio
        print(f"Loading audio from {audio_path}...")
        self.audio_data, self.sr = librosa.load(audio_path, sr=22050)  # Standard rate
        self.duration = len(self.audio_data) / self.sr
        self.total_frames = int(self.duration * fps)
        
        # Load logo
        print(f"Loading logo from {logo_path}...")
        original_logo = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
        if original_logo is None:
            raise FileNotFoundError(f"Logo not found: {logo_path}")
            
        # Ensure logo has alpha channel
        if len(original_logo.shape) < 3 or original_logo.shape[2] == 3:
            original_logo = cv2.cvtColor(original_logo, cv2.COLOR_BGR2BGRA)
            
        # 1. Create the cinematic blurred background FIRST using the original square/rectangular logo
        self.create_cinematic_background(original_logo)
        
        # 2. Process the foreground logo (resize and make perfectly circular)
        self.logo = self.process_foreground_logo(original_logo)
        
        # Compute smooth frequency response
        print("Computing audio features (this may take a moment)...")
        self.compute_frequencies()
        
        # Smoothing buffers (like cava)
        self.freq_buffer = np.zeros(64)
        self.freq_smoothing = 0.2  # Lower = smoother falloff
        
    def create_cinematic_background(self, logo):
        """Creates a highly blurred, vignetted background from the logo colors"""
        # Extract RGB channels (ignore alpha for background)
        bg = logo[:, :, :3].copy()
        
        # Scale up to fill the screen (cover)
        h, w = bg.shape[:2]
        scale = max(self.width / w, self.height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        bg = cv2.resize(bg, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Crop to exact resolution from center
        start_x = (new_w - self.width) // 2
        start_y = (new_h - self.height) // 2
        bg = bg[start_y:start_y+self.height, start_x:start_x+self.width]
        
        # Extreme Gaussian Blur (repeated for frosted glass effect)
        for _ in range(3):
            bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=40, sigmaY=40)
            
        # Dim the background significantly so it's ambient
        bg = cv2.convertScaleAbs(bg, alpha=0.35, beta=0)
        
        # Create a vignette mask
        Y, X = np.ogrid[:self.height, :self.width]
        dist_from_center = np.sqrt((X - self.center_x)**2 + (Y - self.center_y)**2)
        max_dist = np.sqrt(self.center_x**2 + self.center_y**2)
        
        # Vignette gradient: 1.0 at center, 0.15 at edges
        vignette = 1.0 - (dist_from_center / max_dist) * 0.85
        vignette = np.clip(vignette, 0, 1)
        
        # Apply vignette
        for c in range(3):
            bg[:, :, c] = (bg[:, :, c] * vignette).astype(np.uint8)
            
        self.base_background = bg.astype(np.uint8)

    def process_foreground_logo(self, logo):
        """Resizes the logo to exactly match the radius and applies a smooth circular mask"""
        size = self.logo_radius * 2
        
        # Crop logo to square first to avoid stretching
        h, w = logo.shape[:2]
        min_dim = min(h, w)
        sy = (h - min_dim) // 2
        sx = (w - min_dim) // 2
        square_logo = logo[sy:sy+min_dim, sx:sx+min_dim].copy()
        
        # Resize to final dimension
        logo_resized = cv2.resize(square_logo, (size, size), interpolation=cv2.INTER_AREA)
        
        # Create a high-quality circular mask with anti-aliasing
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.circle(mask, (size // 2, size // 2), (size // 2) - 2, 255, -1)
        mask = cv2.GaussianBlur(mask, (5, 5), 0) # Smooth edges
        
        # Apply mask to alpha channel
        alpha = logo_resized[:, :, 3].astype(float)
        mask_float = mask.astype(float) / 255.0
        
        logo_resized[:, :, 3] = (alpha * mask_float).astype(np.uint8)
        return logo_resized
        
    def compute_frequencies(self):
        """Compute frequency bins for entire audio"""
        # Use STFT with smaller window for better time resolution
        hop_length = self.sr // self.fps  # One hop per frame
        
        # Compute spectrogram
        D = librosa.stft(self.audio_data, n_fft=2048, hop_length=hop_length)
        S = np.abs(D)
        
        # Convert to mel scale (like cava uses)
        self.mel_spec = librosa.power_to_db(
            librosa.feature.melspectrogram(S=S, sr=self.sr, n_mels=64),
            ref=np.max
        )
        
        # Normalize to 0-1
        self.mel_spec = np.clip((self.mel_spec + 80) / 80, 0, 1)
        
        print(f"  Computed {self.mel_spec.shape[1]} frequency frames")
    
    def overlay_logo(self, frame, logo):
        """Fast alpha blending for the logo"""
        h, w = logo.shape[:2]
        x1 = self.center_x - w // 2
        y1 = self.center_y - h // 2
        
        # Slice alpha channel and normalize
        alpha_logo = logo[:, :, 3] / 255.0
        alpha_frame = 1.0 - alpha_logo
        
        for c in range(3):
            frame[y1:y1+h, x1:x1+w, c] = (
                alpha_logo * logo[:, :, c] +
                alpha_frame * frame[y1:y1+h, x1:x1+w, c]
            )
        return frame
    
    def get_smoothed_frequencies(self, frame_idx):
        """Get frequency data with cava-like smoothing"""
        # Get current frame's frequencies
        spec_idx = min(frame_idx, self.mel_spec.shape[1] - 1)
        current_freqs = self.mel_spec[:, spec_idx]
        
        # Exponential smoothing (like cava's gravity effect)
        self.freq_buffer = (
            self.freq_smoothing * current_freqs + 
            (1 - self.freq_smoothing) * self.freq_buffer
        )
        
        return self.freq_buffer.copy()
    
    def draw_circular_visualization(self, frame, frequencies, radius, num_bars=64, rotation=0):
        """Draw ultra-smooth circular visualization radiating from the EXACT edge of the logo"""
        if len(frequencies) < num_bars:
            frequencies = np.pad(frequencies, (0, num_bars - len(frequencies)))
        else:
            frequencies = frequencies[:num_bars]
        
        angle_step = 360 / num_bars
        
        for i in range(num_bars):
            angle = np.radians(i * angle_step + rotation)
            freq = frequencies[i]
            
            # Smooth bar scaling (cava-like)
            bar_length = freq * 180 + 3
            
            # Starts EXACTLY at the logo radius + 2px gap to prevent overlap artifacts
            inner_r = radius + 2
            outer_r = inner_r + bar_length
            
            bar_x1 = int(self.center_x + inner_r * np.cos(angle))
            bar_y1 = int(self.center_y + inner_r * np.sin(angle))
            bar_x2 = int(self.center_x + outer_r * np.cos(angle))
            bar_y2 = int(self.center_y + outer_r * np.sin(angle))
            
            # Cinematic Color transitions
            hue = int(180 * (i / num_bars))
            saturation = int(100 + freq * 155)  # High saturation when loud
            value = int(150 + freq * 105)       # Bright when loud
            
            color_hsv = np.uint8([[[hue, saturation, value]]])
            color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
            color = tuple(int(c) for c in color_bgr)
            
            # Variable thickness based on frequency
            thickness = max(3, int(4 + freq * 6))
            cv2.line(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), color, thickness)
            
            # Glow at bar ends for high frequencies
            if freq > 0.3:
                glow_radius = int(freq * 7)
                cv2.circle(frame, (bar_x2, bar_y2), glow_radius, color, -1)
        
        return frame
    
    def generate_video(self):
        """Generate the visualization video"""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, self.fps, (self.width, self.height))
        
        print(f"Generating {self.total_frames} frames at {self.fps} FPS...")
        
        for frame_idx in range(self.total_frames):
            frequencies = self.get_smoothed_frequencies(frame_idx)
            
            # --- The Magic: Audio-Reactive Background ---
            # Take average of bass/low-mids (first 8 bins) to pulse the background
            bass_intensity = np.mean(frequencies[:8])
            
            # Calculate brightness multiplier (1.0 to 1.7 depending on bass)
            pulse_mult = 1.0 + (bass_intensity * 0.7)
            
            # Apply pulse to base background
            if pulse_mult > 1.01:
                frame = cv2.convertScaleAbs(self.base_background, alpha=pulse_mult, beta=0)
            else:
                frame = self.base_background.copy()
            
            # Draw visualization perfectly adjacent to the logo
            # rotation = 0 as requested by user previously
            frame = self.draw_circular_visualization(frame, frequencies, radius=self.logo_radius, num_bars=64, rotation=0)
            
            # Overlay the central logo
            frame = self.overlay_logo(frame, self.logo)
            
            # A subtle inner shadow/ring to cleanly separate logo from bars
            cv2.circle(frame, (self.center_x, self.center_y), self.logo_radius, (30, 30, 30), 2)
            
            out.write(frame)
            
            if (frame_idx + 1) % (self.fps * 5) == 0:
                elapsed = (frame_idx + 1) / self.fps
                print(f"  Frame {frame_idx + 1}/{self.total_frames} ({elapsed:.1f}s / {self.duration:.1f}s)")
        
        out.release()
        print(f"Video saved to {self.output_path}")
    
    def add_audio_to_video(self):
        """Add audio track to video and compress to small size"""
        temp_video = "temp_no_audio.mp4"
        os.rename(self.output_path, temp_video)
        
        print("Adding audio track and compressing...")
        cmd = [
            'ffmpeg', '-i', temp_video, '-i', self.audio_path,
            '-c:v', 'libx264', '-crf', '26', '-preset', 'medium', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-map', '0:v:0', '-map', '1:a:0',
            '-shortest', self.output_path, '-y'
        ]
        
        subprocess.run(cmd, check=True)
        os.remove(temp_video)
        print(f"✅ Final video: {self.output_path}")


def main():
    AUDIO_FILE = "input.mp3"
    LOGO_FILE = "logo.png"
    OUTPUT_FILE = "output.mp4"
    FPS = 60  # Higher FPS = smoother like cava
    RESOLUTION = (1280, 720)
    
    if not os.path.exists(AUDIO_FILE):
        print(f"Error: {AUDIO_FILE} not found")
        return
    
    if not os.path.exists(LOGO_FILE):
        print(f"Error: {LOGO_FILE} not found")
        return
    
    viz = AudioVisualizerWithLogo(AUDIO_FILE, LOGO_FILE, OUTPUT_FILE, FPS, RESOLUTION)
    viz.generate_video()
    viz.add_audio_to_video()
    print("\n✨ Done!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
        logo_file = sys.argv[2] if len(sys.argv) > 2 else "logo.png"
        output_file = sys.argv[3] if len(sys.argv) > 3 else "output.mp4"
        fps = int(sys.argv[4]) if len(sys.argv) > 4 else 60
        
        if not os.path.exists(audio_file):
            print(f"Error: {audio_file} not found")
            sys.exit(1)
        if not os.path.exists(logo_file):
            print(f"Error: {logo_file} not found")
            sys.exit(1)
        
        viz = AudioVisualizerWithLogo(audio_file, logo_file, output_file, fps)
        viz.generate_video()
        viz.add_audio_to_video()
    else:
        main()
