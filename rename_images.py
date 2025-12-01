import os
import sys

def rename_images_in_folder(folder_path="captured_images", start_number=1):
    """
    Renames all image files in a folder to a sequential number,
    preserving the original file extension and sorting by creation time.
    """
    if not os.path.isdir(folder_path):
        print(f"Error: Folder '{folder_path}' not found.")
        return

    try:
        # Get a list of files in the directory
        files = os.listdir(folder_path)

        # Filter for image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.gif', '.bmp']
        image_files = [f for f in files if os.path.splitext(f)[1].lower() in image_extensions]

        if not image_files:
            print(f"No image files found in '{folder_path}'.")
            return

        # Sort files by creation time
        image_files.sort(key=lambda f: os.path.getctime(os.path.join(folder_path, f)))

        # Rename files sequentially
        for i, filename in enumerate(image_files):
            file_extension = os.path.splitext(filename)[1]
            new_filename = f"{start_number + i}{file_extension}"
            
            old_path = os.path.join(folder_path, filename)
            new_path = os.path.join(folder_path, new_filename)

            if old_path == new_path:
                continue

            os.rename(old_path, new_path)
            print(f"Renamed '{filename}' to '{new_filename}'")

        print(f"\nRenaming complete. Next number would be {start_number + len(image_files)}.")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    # You can change the start_number here
    rename_images_in_folder(start_number=169)
