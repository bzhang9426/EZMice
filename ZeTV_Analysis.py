import cv2
import numpy as np
import csv
from scipy import ndimage


class VideoAnalyzer:
    def __init__(self, video_path, raw_plate_corners, target_size=(1456,1088), k1=-0.3, k2=0.05, zoom=1.0):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 2.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Margin in rectified target_size pixels (adjust to align with outer well walls)
        self.pmarg_x = 40.0
        self.pmarg_y = 40.0
        self.target_w, self.target_h = target_size

        # Lens & perspective parameters
        self.cx, self.cy = self.width / 2.0, self.height / 2.0
        self.radius = np.sqrt(self.cx**2 + self.cy**2)
        self.k1, self.k2, self.zoom = k1, k2, zoom

        # Compute homography from undistorted plate corners -> target rectangle
        undist_corners = self._raw_to_undistort_vec(np.array(raw_plate_corners, dtype=np.float32))
        dst_rect = np.array([
            [0, 0],
            [self.target_w, 0],
            [self.target_w, self.target_h],
            [0, self.target_h]
        ], dtype=np.float32)

        self.H = cv2.getPerspectiveTransform(undist_corners, dst_rect)
        self.H_inv = np.linalg.inv(self.H)  # Inverse homography for backward mapping

        # Build the distorted 96-well label_matrix and crop box once
        self.well_boxes = self.initialize_dewarp()
        self.label_matrix, self.crop_box = self._build_raw_label_matrix()

    def initialize_dewarp(self):
        """Defines the 8x12 well grid in rectified target_size coordinates."""
        row_step = (self.target_h - 2 * self.pmarg_y) / 8.0   # 8 rows (A-H) along height (Y)
        col_step = (self.target_w - 2 * self.pmarg_x) / 12.0  # 12 cols (1-12) along width (X)
        well_boxes = []
        for r in range(8):
            for c in range(12):
                x1 = self.pmarg_x + c * col_step
                y1 = self.pmarg_y + r * row_step
                x2 = self.pmarg_x + (c + 1) * col_step
                y2 = self.pmarg_y + (r + 1) * row_step
                well_boxes.append((r, c, x1, y1, x2, y2))
        return well_boxes

    def _raw_to_undistort_vec(self, pts):
        """Vectorized radial undistortion: raw (N, 2) -> undistorted (N, 2)."""
        dx = pts[:, 0] - self.cx # Isolate and normalize x-coords relative to center
        dy = pts[:, 1] - self.cy # Isolate and normalize y-coords relative to center
        dist = np.sqrt(dx**2 + dy**2)
        r_raw = dist / self.radius # Normalize radial distance to [0, 1] range = g(r) (fisheye distance)
        # Radial lens distortion formula: g(r) = r * (1 + k_1 * r^2 + k_2 * r^4) * zoom
        r = r_raw / self.zoom # Starting guess for Newton's method: assume no distortion (r = r_raw / zoom)
        # Solve for r (true distance) using Newton-Raphson iterations to invert the distortion function
        ### Newton's method: r_{n+1} = r_n - f(r_n)/f'(r_n) where f(r) = r * (1 + k1 * r^2 + k2 * r^4) * zoom - r_raw
        # r_{n+1} gets progressively closer to the true radius, function converges to y-intercept
        for _ in range(5):
            r2 = r * r
            f = r * (1.0 + self.k1 * r2 + self.k2 * r2 * r2) * self.zoom - r_raw # Calculate current guess's function (goal is for f to approach 0)
            df = (1.0 + 3.0 * self.k1 * r2 + 5.0 * self.k2 * r2 * r2) * self.zoom # Derivative of f(r) with respect to r
            r -= np.where(r_raw > 1e-8, f / df, 0.0) # Prevent division by zero for points at the center (r_raw => 0)

        scale = np.where(dist > 1e-8, (r * self.radius) / dist, 1.0) # Computes scaling factor turning fisheye distance to real distance
        return np.column_stack([self.cx + dx * scale, self.cy + dy * scale]).astype(np.float32) # Return true coordinates in undistorted space

    def _undistort_to_raw_vec(self, pts):
        """Vectorized forward distortion: undistorted (N, 2) -> raw distorted (N, 2)."""
        dx = pts[:, 0] - self.cx
        dy = pts[:, 1] - self.cy
        r2 = (dx**2 + dy**2) / (self.radius**2)
        factor = (1.0 + self.k1 * r2 + self.k2 * (r2**2)) * self.zoom
        return np.column_stack([self.cx + dx * factor, self.cy + dy * factor]).astype(np.float32)
    
    def _build_raw_label_matrix(self):
        """Projects the 96 rectified well boxes backward into raw camera coordinates."""
        border_rect = np.array([
            [0, 0],
            [self.target_w, 0],
            [self.target_w, self.target_h],
            [0, self.target_h]
        ], dtype=np.float32).reshape(-1, 1, 2) # Target border for undistorted plate rectangle
        border_undist = cv2.perspectiveTransform(border_rect, self.H_inv).reshape(-1, 2) # Map target rectangle back to undistorted plate coordinates (tilted, but no fisheye)
        border_raw = self._undistort_to_raw_vec(border_undist) # Map tilted rectangle back to distorted plate coordinates (tilted and fisheye)
        
        # Compute the bounding box of the distorted plate rectangle in raw camera coordinates
        x0, y0, bw, bh = cv2.boundingRect(border_raw.astype(np.int32))
        x0, y0 = max(0, x0), max(0, y0)
        bw, bh = min(self.width - x0, bw), min(self.height - y0, bh) # Ensure bounding box fits within the raw image dimensions

        # Map every pixel in the cropped raw bounding box into rectified target space
        gy, gx = np.mgrid[y0:y0+bh, x0:x0+bw] # Create a grid of pixel coordinates in the cropped raw bounding box
        raw_grid = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32) # Combines x and y coordinates into a single array of shape (N, 2) for undistortion
        undist_grid = self._raw_to_undistort_vec(raw_grid) # Unfisheye the coordinates
        rect_grid = cv2.perspectiveTransform(undist_grid.reshape(-1, 1, 2), self.H).reshape(-1, 2) # Untilt the coordinates

        # Paint well IDs 1..96 (inset by 10% to ignore plastic well walls)
        label_flat = np.zeros(len(rect_grid), dtype=np.int32)
        for well_idx, (_, _, x1, y1, x2, y2) in enumerate(self.well_boxes, start=1):
            pad_x = (x2 - x1) * 0.10
            pad_y = (y2 - y1) * 0.10
            inside = (
                (rect_grid[:, 0] >= x1 + pad_x) & (rect_grid[:, 0] <= x2 - pad_x) &
                (rect_grid[:, 1] >= y1 + pad_y) & (rect_grid[:, 1] <= y2 - pad_y)
            ) # Create true/false mask for pixels inside the well box (with padding)
            label_flat[inside] = well_idx # Label these true pixels with the well index (1-96)

        return label_flat.reshape(bh, bw), (x0, y0, bw, bh)

    def build_background_model(self, num_samples=30):
        """Computes pixel-wise median across sampled frames inside the cropped ROI."""
        x0, y0, bw, bh = self.crop_box
        sample_indices = np.linspace(0, max(0, self.frame_count - 1), num_samples, dtype=int)
        samples = []

        for idx in sample_indices:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)) # Jump to the specified frame index
            ret, frame = self.cap.read()
            if ret:
                gray_crop = cv2.cvtColor(frame[y0:y0+bh, x0:x0+bw], cv2.COLOR_BGR2GRAY)
                samples.append(gray_crop)

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Rewind reader to Frame 0
        return np.median(samples, axis=0).astype(np.uint8) ### Finds median brightness of 30 samples, should return blank background plate

    def analyze_and_save_csv(self, output_csv, diff_thresh=25):
        """Streams through the video, computes 96-well speeds, and writes directly to CSV."""
        bg_model = self.build_background_model(num_samples=30)
        x0, y0, bw, bh = self.crop_box
        well_ids = np.arange(1, 97)
        prev_centroids = None

        with open(output_csv, mode='w', newline='') as file:
            writer = csv.writer(file) # Write CSV header and initialize writer
            header = ['Frame', 'Time (s)'] + [f"{chr(65+r)}{c+1}" for r, c, _, _, _, _ in self.well_boxes]
            writer.writerow(header)
            # Loop through each frame in the video
            for frame_idx in range(self.frame_count):
                ret, frame = self.cap.read()
                if not ret:
                    break
                if frame_idx % 100 == 0:
                    print(frame_idx, "/", self.frame_count) # Print progress every 100 frames
                # 1. Crop & subtract static background
                gray_crop = cv2.cvtColor(frame[y0:y0+bh, x0:x0+bw], cv2.COLOR_BGR2GRAY)
                diff = cv2.absdiff(gray_crop, bg_model)
                _, binary_mask = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY) # Binary mask of current frame - background

                # 2. Vectorized 96-well center of mass + sparse coordinate projection
                rect_centroids = np.full((96, 2), np.nan, dtype=np.float32) # Creates new 96x2 array filled with NaN for centroids

                if np.any(binary_mask): # Checks if there is any difference from the background
                    coms = np.array( # Calculates the center of mass for each well in the binary mask using the label matrix
                        ndimage.center_of_mass(binary_mask, labels=self.label_matrix, index=well_ids), # Groups pixels by label 1,96, weighs by binary mask (1 or 0)
                        dtype=np.float32
                    )
                    valid = ~np.isnan(coms[:, 0]) # Creates a boolean mask for wells that have a valid center of mass (not NaN)
                    if np.any(valid): # If any center of masses were detected, proceed to undistort and rectify their coordinates
                        raw_xy = np.column_stack([coms[valid, 1] + x0, coms[valid, 0] + y0])
                        undist_xy = self._raw_to_undistort_vec(raw_xy)
                        rect_centroids[valid] = cv2.perspectiveTransform(
                            undist_xy.reshape(-1, 1, 2), self.H
                        ).reshape(-1, 2)

                # 3. Centroid carry-forward & velocity calculation
                if prev_centroids is not None:
                    nan_mask = np.isnan(rect_centroids[:, 0]) # Creates a boolean mask for wells that have NaN centroids in the current frame
                    rect_centroids[nan_mask] = prev_centroids[nan_mask] # Carries forward the previous centroids for corresponding wells from previous frame
                    displacements = np.linalg.norm(rect_centroids - prev_centroids, axis=1) # norm computes size of matrix (Euclidean distance) between current and previous centroids
                    speeds = np.where(np.isnan(displacements), 0.0, displacements * self.fps)
                else:
                    speeds = np.zeros(96, dtype=np.float32) # For the first frame, speeds are initialized to zero

                prev_centroids = rect_centroids # Update previous centroids for the next frame
                time_sec = frame_idx / self.fps
                writer.writerow([frame_idx, f"{time_sec:.2f}"] + [f"{s:.4f}" for s in speeds])

        self.cap.release()

if __name__ == "__main__":
    # 1. Path to your input video
    video_file = input("Enter the path to your video file: ")
    csv_file = video_file.rsplit('.', 1)[0] + "_speeds.csv"  # Output CSV filename based on input video name

    # 2. Raw pixel coordinates (x, y) of the 4 corners of the 96-well plate
    # Order MUST match dst_rect: [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
    corners = [
        [0,0],    # Top-Left
        [1456, 0],   # Top-Right
        [1456, 1088],   # Bottom-Right
        [0, 1088]     # Bottom-Left
    ]

    # 3. Initialize the analyzer (adjust k1, k2, zoom if needed for your lens)
    analyzer = VideoAnalyzer(
        video_path=video_file,
        raw_plate_corners=corners,
        target_size=(1456, 1088),
        k1=-0.3,
        k2=0.05,
        zoom=1.0
    )

    # 4. Run analysis and export results
    analyzer.analyze_and_save_csv(csv_file, diff_thresh=25)
    print("Done! Saved to {}".format(csv_file))
