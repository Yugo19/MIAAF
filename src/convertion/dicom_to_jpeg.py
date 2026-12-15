import os
import pydicom
from PIL import Image, ImageOps
import numpy as np
import cv2

def dicom_to_jpeg(input_folder, output_folder):
    for filename in os.listdir(input_folder):
        if filename.endswith(".dcm"):
            dicom_path = os.path.join(input_folder, filename)
            # Read the DICOM file
            dicom_file = pydicom.dcmread(dicom_path)

            # Extract the image data as a NumPy array
            image_data = dicom_file.pixel_array

            # Normalize the image data to the range 0-255
            image_data = (image_data - np.min(image_data)) / (np.max(image_data) - np.min(image_data))
            image_data = (image_data * 255.0).astype(np.uint8)

            # Apply CLAHE
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            image_data = clahe.apply(image_data)

            # Convert the NumPy array to a PIL Image
            image = Image.fromarray(image_data)

            # Invert the image
            image = ImageOps.invert(image)

            # Resize the image to a consistent size
            max_height = 3048  # Set the maximum height
            max_width = 3048  # Set the maximum width
            image = image.resize((max_width, max_height), Image.LANCZOS)

            # Define the output path
            jpeg_filename = os.path.splitext(filename)[0] + ".jpg"
            jpeg_path = os.path.join(output_folder, jpeg_filename)

            # Save the image as JPEG
            image.save(jpeg_path, 'JPEG')

            print(f"Converted {filename} to {jpeg_filename}")

input_folder = 'data/dicom'
output_folder = 'data/jpeg'
dicom_to_jpeg(input_folder, output_folder)


