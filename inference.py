import os
import glob
import cv2
from ultralytics import YOLO

# --- Configuration ---
# 1. Load your best trained model weights
# IMPORTANT: Replace 'best.pt' with the actual path to your trained model!
# Your model is likely in E:\DeepLearning\runs\detect\my_first_yolov8_run3\weights\best.pt
model = YOLO(r"E:\DeepLearning\runs\detect\my_first_yolov8_run3\weights\best.pt")

# 2. Define the root directory to search for images
ROOT_DIR = "waferphotos"

# 3. Define valid image extensions
IMAGE_EXTENSIONS = ['*.jpg', '*.jpeg', '*.png', '*.bmp']

# 4. Confidence Threshold
CONFIDENCE_THRESHOLD = 0.5 

# --- Main Logic ---

def interactive_inference():
    """
    Finds all images in the root directory and its subfolders, 
    runs YOLOv8 inference, displays the result, and prompts the user.
    """
    
    # Use glob to find all image files recursively
    image_paths = []
    for ext in IMAGE_EXTENSIONS:
        # ** is for searching subdirectories, recursive=True enables it
        pattern = os.path.join(ROOT_DIR, '**', ext)
        image_paths.extend(glob.glob(pattern, recursive=True))

    print(f"✅ Found {len(image_paths)} images for inspection in '{ROOT_DIR}'.")
    
    # Check if any images were found
    if not image_paths:
        print("🛑 No images found. Exiting.")
        return

    # Loop through each image path
    for i, path in enumerate(image_paths):
        print(f"\n--- Processing Image {i + 1}/{len(image_paths)}: {path} ---")

        try:
            # Run inference on the current image
            # save=False to avoid saving hundreds of predicted images
            results = model.predict(source=path, conf=CONFIDENCE_THRESHOLD, save=False, verbose=False)
            
            # The result object contains the annotated image (as a NumPy array)
            # The 'orig_img' is the image data after annotation
            annotated_img = results[0].plot() 
            
            # Display the image using OpenCV
            cv2.imshow("YOLOv8 Wafer Inspection - ESC to Quit | SPACE to Continue", annotated_img)
            
            # Wait for keypress
            # cv2.waitKey(0) waits indefinitely for a keypress
            key = cv2.waitKey(0)

            # Check keypress:
            if key == 27: # 27 is the ASCII code for the ESC key
                print("👋 ESC pressed. Quitting interactive inspection.")
                break
            
            elif key == 32: # 32 is the ASCII code for the Spacebar
                # Spacebar was pressed, continue to the next photo
                print("➡️ Spacebar pressed. Continuing to next photo.")
                continue

            else:
                # Any other key acts as continue
                print(f"Key {key} pressed. Continuing to next photo.")
                continue
                
        except Exception as e:
            print(f"❌ Error processing {path}: {e}")
            
    # Clean up the OpenCV windows
    cv2.destroyAllWindows()
    print("\n✨ Interactive inspection complete.")


if __name__ == "__main__":
    interactive_inference()