import os
import pydicom as dicom
import glob
import numpy as np
from fastai.medical.imaging import *

files_path = ""

def read_files(files_path):
    dicom_files = glob.glob(os.path.join(files_path, "*.dcm"))
    images = []
    for file in dicom_files:
        try:
            ds = dicom.dcmread(file)
            image = ds.pixel_array
            images.append(image)
        except Exception as e:
            print(f"Error reading file {file}: {str(e)}")
    return images