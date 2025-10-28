import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import cv2
import numpy as np
from collections import defaultdict
from ultralytics import YOLO, solutions

# Global variables to store the calibration points and mouse position
calibration_points = []
mouse_pos = None

# Dictionary to store tracking history for speed calculation
track_history = defaultdict(lambda: [])

# Perspective transformation variables
perspective_matrix = None
real_world_scale = None

# Mouse callback function to get the calibration points
def mouse_callback(event, x, y, flags, param):
    global calibration_points, mouse_pos
    if event == cv2.EVENT_MOUSEMOVE:
        mouse_pos = (x, y)
    elif event == cv2.EVENT_LBUTTONDOWN:
        if len(calibration_points) < 4:
            calibration_points.append((x, y))
            print(f"Calibration point {len(calibration_points)} set at ({x}, {y})")

def setup_perspective_calibration(frame):
    """Setup perspective transformation for accurate distance measurement"""
    global perspective_matrix, real_world_scale, calibration_points
    
    cv2.namedWindow("Perspective Calibration")
    cv2.setMouseCallback("Perspective Calibration", mouse_callback)
    
    print("=== PERSPECTIVE CALIBRATION ===")
    print("Click 4 points to define a rectangular area on the road:")
    print("1. Top-left corner of road rectangle")
    print("2. Top-right corner of road rectangle") 
    print("3. Bottom-right corner of road rectangle")
    print("4. Bottom-left corner of road rectangle")
    print("Make sure the rectangle represents a known real-world distance!")
    
    while len(calibration_points) < 4:
        frame_copy = frame.copy()
        
        # Draw existing points
        for i, point in enumerate(calibration_points):
            cv2.circle(frame_copy, point, 8, (0, 0, 255), -1)
            cv2.putText(frame_copy, str(i+1), (point[0]+10, point[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw lines between consecutive points
        if len(calibration_points) > 1:
            for i in range(len(calibration_points)-1):
                cv2.line(frame_copy, calibration_points[i], calibration_points[i+1], (0, 255, 0), 2)
        
        # Show preview line to current mouse position
        if len(calibration_points) > 0 and mouse_pos:
            cv2.line(frame_copy, calibration_points[-1], mouse_pos, (255, 255, 0), 2)
        
        # Close the rectangle if we have 3 points
        if len(calibration_points) == 3 and mouse_pos:
            cv2.line(frame_copy, calibration_points[0], mouse_pos, (255, 255, 0), 2)
        
        # Instructions
        instruction = f"Click point {len(calibration_points)+1}/4 for perspective calibration"
        cv2.putText(frame_copy, instruction, (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imshow("Perspective Calibration", frame_copy)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv2.destroyWindow("Perspective Calibration")
    
    if len(calibration_points) == 4:
        # Get real-world dimensions from user
        print("\n=== REAL-WORLD MEASUREMENTS ===")
        try:
            road_width = float(input("Enter the width of the selected road area in meters: "))
            road_length = float(input("Enter the length of the selected road area in meters: "))
        except ValueError:
            print("Invalid input! Using default values: 10m x 20m")
            road_width = 10.0
            road_length = 20.0
        
        # Define source points (the quadrilateral selected by user)
        src_points = np.float32(calibration_points)
        
        # Define destination points (a rectangle in bird's eye view)
        # We'll use a 400x800 pixel rectangle for the transformed view
        transform_width = 400
        transform_height = 800
        dst_points = np.float32([
            [0, 0],                                    # Top-left
            [transform_width, 0],                      # Top-right  
            [transform_width, transform_height],       # Bottom-right
            [0, transform_height]                      # Bottom-left
        ])
        
        # Calculate perspective transformation matrix
        perspective_matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        
        # Calculate real-world scale (meters per pixel in transformed view)
        real_world_scale = {
            'width_scale': road_width / transform_width,   # meters per pixel horizontally
            'length_scale': road_length / transform_height  # meters per pixel vertically
        }
        
        print(f"Perspective calibration complete!")
        print(f"Transform area: {transform_width}x{transform_height} pixels")
        print(f"Real dimensions: {road_width}m x {road_length}m")
        print(f"Scale: {real_world_scale['width_scale']:.4f}m/pixel (width), {real_world_scale['length_scale']:.4f}m/pixel (length)")
        
        return True
    else:
        print("Calibration failed! Not enough points selected.")
        return False

def transform_point_to_birds_eye(point):
    """Transform a point from camera view to bird's eye view"""
    if perspective_matrix is None:
        return None
    
    # Transform the point using perspective matrix
    point_array = np.array([[point]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(point_array, perspective_matrix)
    return tuple(transformed[0][0].astype(int))

def calculate_real_world_distance(point1_transformed, point2_transformed):
    """Calculate real-world distance between two points in bird's eye view"""
    if real_world_scale is None or point1_transformed is None or point2_transformed is None:
        return 0
    
    # Calculate pixel distance in transformed space
    dx = point2_transformed[0] - point1_transformed[0]
    dy = point2_transformed[1] - point1_transformed[1]
    
    # Convert to real-world distance using appropriate scales
    real_dx = dx * real_world_scale['width_scale']
    real_dy = dy * real_world_scale['length_scale']
    
    # Calculate actual distance in meters
    distance_meters = np.sqrt(real_dx**2 + real_dy**2)
    return distance_meters

def calculate_accurate_speed(track_id, current_center, frame_count, fps):
    """Calculate accurate speed using perspective transformation"""
    if perspective_matrix is None:
        return 0
    
    # Store tracking history with transformed coordinates
    transformed_center = transform_point_to_birds_eye(current_center)
    if transformed_center is None:
        return 0
    
    track_history[track_id].append((current_center, transformed_center, frame_count))
    
    # Keep only recent history (last 30 frames for smoother calculation)
    if len(track_history[track_id]) > 30:
        track_history[track_id] = track_history[track_id][-30:]
    
    # Need at least 10 frames for reliable speed calculation
    if len(track_history[track_id]) < 10:
        return 0
    
    # Calculate speed using multiple time intervals for better accuracy
    speeds = []
    history = track_history[track_id]
    
    # Use last 5, 10, 15 frames for averaging
    for frame_diff in [5, 10, 15]:
        if len(history) >= frame_diff:
            old_entry = history[-frame_diff]
            current_entry = history[-1]
            
            # Calculate real-world distance
            distance_meters = calculate_real_world_distance(
                old_entry[1], current_entry[1]
            )
            
            # Calculate time difference
            time_diff = (current_entry[2] - old_entry[2]) / fps
            
            if time_diff > 0 and distance_meters > 0:
                speed_mps = distance_meters / time_diff
                speed_kmh = speed_mps * 3.6
                
                # Filter out unrealistic speeds (0-200 km/h)
                if 0 < speed_kmh < 200:
                    speeds.append(speed_kmh)
    
    # Return average speed for stability
    return np.mean(speeds) if speeds else 0

# Load the YOLO model
model = YOLO('yolo11l.pt')
names = model.model.names

# Open the video file
cap = cv2.VideoCapture('/Users/nareshnallabothula/cv project/Vehicle-Detection-and-Counter-using-Yolo11/test videos/2103099-uhd_3840_2160_30fps.mp4')
assert cap.isOpened(), "Error reading video file"
w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))

# Initialize the video writer
output_path = "accurate_speed_estimation.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

# Setup perspective calibration on the first frame
ret, first_frame = cap.read()
if not ret:
    print("Error: Could not read the first frame of the video.")
    cap.release()
    exit()

calibration_success = setup_perspective_calibration(first_frame.copy())
if not calibration_success:
    print("Calibration failed! Exiting...")
    cap.release()
    exit()

# Reset video capture to the beginning
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# Variables for tracking
frame_count = 0
vehicle_speeds = {}  # Store calculated speeds for each vehicle
speed_update_interval = 5  # Update speed every N frames for stability

# Main loop to process the video
while cap.isOpened():
    success, im0 = cap.read()
    if not success:
        print("Video frame is empty or video processing has been successfully completed.")
        break

    frame_count += 1

    # Track objects using the model
    tracks = model.track(im0, persist=True, show=False, classes=[1, 2, 3, 5, 6, 7], 
                        conf=0.5, iou=0.5, tracker="bytetrack.yaml")

    # Process detections
    if tracks[0].boxes is not None and len(tracks[0].boxes) > 0:
        boxes = tracks[0].boxes.xyxy.cpu().numpy()
        track_ids = tracks[0].boxes.id
        class_ids = tracks[0].boxes.cls.cpu().numpy()
        confidences = tracks[0].boxes.conf.cpu().numpy()

        if track_ids is not None:
            track_ids = track_ids.cpu().numpy()
            for i, (box, track_id, cls_id, conf) in enumerate(zip(boxes, track_ids, class_ids, confidences)):
                x1, y1, x2, y2 = map(int, box)

                # Calculate center of bounding box
                center_x = int((x1 + x2) / 2)
                center_y = int(y2)  # Use bottom of bounding box for road contact point

                # Calculate speed every few frames for stability
                if frame_count % speed_update_interval == 0:
                    speed = calculate_accurate_speed(int(track_id), (center_x, center_y), frame_count, fps)
                    if speed > 0:
                        vehicle_speeds[int(track_id)] = speed

                # Get stored speed if available
                speed = vehicle_speeds.get(int(track_id), 0)

                # Draw bounding box
                cv2.rectangle(im0, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Prepare label with class name, ID, and speed
                if speed > 0:
                    label = f"{names[int(cls_id)]} ID:{int(track_id)} {speed:.1f} km/h"
                    color = (0, 255, 0) if speed <= 60 else (0, 165, 255) if speed <= 80 else (0, 0, 255)
                else:
                    label = f"{names[int(cls_id)]} ID:{int(track_id)} Calculating..."
                    color = (128, 128, 128)

                # Draw label background
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(im0, (x1, y1 - label_h - 8), (x1 + label_w, y1), color, -1)

                # Draw label text
                cv2.putText(im0, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                # Draw tracking point (bottom center of bounding box)
                cv2.circle(im0, (center_x, center_y), 4, (255, 0, 0), -1)

    # Draw calibration area overlay (semi-transparent)
    if len(calibration_points) == 4:
        overlay = im0.copy()
        pts = np.array(calibration_points, np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [pts], (0, 255, 255))
        cv2.addWeighted(overlay, 0.1, im0, 0.9, 0, im0)
        cv2.polylines(im0, [pts], True, (0, 255, 255), 2)

    # Draw calibration info
    info_text = "Perspective Calibrated - Speed Accurate"
    cv2.putText(im0, info_text, (50, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Display the frame
    cv2.imshow("Accurate Speed Estimation", im0)

    # Write the frame to the output video
    video_writer.write(im0)

    # Exit on 'q' press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
video_writer.release()
cv2.destroyAllWindows()
print(f"Processed video saved as {output_path}")
print("Speed calculation now uses perspective transformation for accuracy!")