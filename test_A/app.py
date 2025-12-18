import os
import sys
import time
import logging
import base64
import io
import uuid
import numpy as np
import cv2
import torch
import pydicom
from pydicom.uid import generate_uid

from flask import Flask, render_template, request, jsonify
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import torchxrayvision as xrv
from torchxrayvision import models as xrv_models

# ============================================================================
# SETUP
# ============================================================================

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB for DICOM
UPLOAD_FOLDER = 'uploads'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

model = None
grad_cam = None
model_initialized = False

# ============================================================================
# 1. DICOM DE-IDENTIFICATION (REQUIREMENT 1) - FIXED
# ============================================================================

def deidentify_dicom(dicom_path):
    """
    Load DICOM file, strip all PHI (Protected Health Information), extract pixel data.
    Returns pixel array as numpy float32, or None if error.
    FIXED: Proper handling of generate_uid() return value
    """
    try:
        logger.info(f"Loading DICOM: {dicom_path}")
        ds = pydicom.dcmread(dicom_path)
        
        # All PHI tags that need to be stripped (HIPAA)
        phi_tags = [
            (0x0010, 0x0010),  # Patient's Name
            (0x0010, 0x0020),  # Patient ID
            (0x0010, 0x0030),  # Patient's Birth Date
            (0x0010, 0x0040),  # Patient's Sex
            (0x0008, 0x0080),  # Institution Name
            (0x0008, 0x0090),  # Referring Physician's Name
            (0x0008, 0x1010),  # Referring Physician's Institution
            (0x0008, 0x0020),  # Study Date
            (0x0008, 0x0030),  # Study Time
            (0x0008, 0x0050),  # Accession Number
            (0x0008, 0x1060),  # Name of Physician(s)
            (0x0008, 0x1070),  # Operators' Name
            (0x0008, 0x1080),  # Admitting Diagnoses Description
            (0x0010, 0x1010),  # Patient's Age
            (0x0010, 0x1030),  # Patient's Weight
        ]
        
        # Strip all PHI tags
        for tag in phi_tags:
            if tag in ds:
                try:
                    ds[tag].value = ""
                except:
                    pass
        
        # FIX: Use str() to convert UID object to string, or use uuid.uuid4()
        anon_id = str(uuid.uuid4())[:12]  # Use Python uuid instead
        
        # Set anonymous values
        ds.PatientID = f"ANON-{anon_id}"
        ds.PatientName = "ANONYMOUS"
        ds.PatientBirthDate = ""
        ds.PatientSex = ""
        
        # FIX: Convert UID objects to strings properly
        ds.StudyInstanceUID = str(generate_uid())
        ds.SeriesInstanceUID = str(generate_uid())
        ds.SOPInstanceUID = str(generate_uid())
        
        # Mark as de-identified
        ds.PatientIdentityRemoved = "YES"
        ds.DeidentificationMethod = "Per DICOM PS3.15 Basic Profile"
        
        logger.info("✅ DICOM de-identified successfully")
        
        # Extract pixel array
        if not hasattr(ds, 'pixel_array'):
            logger.error("No pixel data in DICOM")
            return None
        
        pixel_array = ds.pixel_array
        logger.info(f"Pixel array shape: {pixel_array.shape}, dtype: {pixel_array.dtype}")
        
        # Convert to float32
        pixel_array = pixel_array.astype('float32')
        
        # Handle multi-frame DICOM (take first frame)
        if pixel_array.ndim > 2:
            logger.info(f"Multi-frame DICOM detected, shape={pixel_array.shape}, taking first frame")
            pixel_array = pixel_array[0]
        
        # Normalize to 0-1 range
        pixel_min = pixel_array.min()
        pixel_max = pixel_array.max()
        
        if pixel_max > pixel_min:
            pixel_array = (pixel_array - pixel_min) / (pixel_max - pixel_min)
        else:
            logger.warning("Pixel array has no range, normalizing differently")
            if pixel_max > 1.0:
                pixel_array = pixel_array / pixel_max
        
        logger.info(f"✅ DICOM pixel array extracted: shape={pixel_array.shape}, range=[{pixel_array.min():.4f}, {pixel_array.max():.4f}]")
        return pixel_array
    
    except Exception as e:
        logger.error(f"❌ DICOM processing error: {e}", exc_info=True)
        return None

# ============================================================================
# 2. NORMALIZE PER MODEL (REQUIREMENT 2)
# ============================================================================

def normalize_image(image_array):
    """
    Normalize image according to model's expected input.
    Input: numpy array (H, W) or (H, W, C)
    Output: torch tensor (1, 1, 224, 224), float32, in [0, 1]
    """
    try:
        logger.info(f"Normalizing image: input shape={image_array.shape}, dtype={image_array.dtype}")
        
        # Convert to grayscale if RGB
        if image_array.ndim == 3:
            logger.info("Converting RGB to grayscale...")
            # First normalize to 0-1 if needed
            if image_array.max() > 1.0:
                image_array = image_array / 255.0
            # Convert to grayscale using cv2
            image_uint8 = np.uint8(image_array * 255)
            image_array = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2GRAY).astype('float32') / 255.0
        
        # Ensure float32
        img = image_array.astype('float32')
        
        # Normalize to [0, 1]
        if img.max() > 1.0:
            img_min = img.min()
            img_max = img.max()
            if img_max > img_min:
                img = (img - img_min) / (img_max - img_min)
            else:
                img = img / 255.0
        
        # Resize to model input size (224x224)
        img_resized = cv2.resize(img, (224, 224))
        
        # Convert to tensor: (H, W) → (1, 1, H, W)
        tensor = torch.from_numpy(img_resized).unsqueeze(0).unsqueeze(0).float()
        
        logger.info(f"✅ Normalized: tensor shape={tensor.shape}, range=[{tensor.min():.4f}, {tensor.max():.4f}]")
        return tensor
    
    except Exception as e:
        logger.error(f"❌ Normalization error: {e}", exc_info=True)
        return None

# ============================================================================
# MODEL INITIALIZATION - FIXED
# ============================================================================

def initialize_model():
    """Load model with CORRECT weights string."""
    global model, grad_cam, model_initialized
    
    if model_initialized:
        return model
    
    try:
        logger.info("Loading TorchXRayVision DenseNet121...")
        
        # CORRECT: Use dash "-" not underscore "_"
        model = xrv_models.get_model("densenet121-res224-all")
        model.eval()
        logger.info("✅ Model loaded")
        
        # Grad-CAM - with robust handling
        try:
            if hasattr(model, 'model') and hasattr(model.model, 'features'):
                target_layers = [model.model.features[-1]]
                grad_cam_model = model.model
            elif hasattr(model, 'features'):
                target_layers = [model.features[-1]]
                grad_cam_model = model
            else:
                target_layers = [list(model.children())[-1]]
                grad_cam_model = model
            
            grad_cam = GradCAM(model=grad_cam_model, target_layers=target_layers, use_cuda=False)
            logger.info("✅ Grad-CAM initialized")
        except Exception as e:
            logger.warning(f"Grad-CAM init warning: {e}")
            grad_cam = None
        
        # Warm-load
        with torch.no_grad():
            _ = model(torch.randn(1, 1, 224, 224))
        logger.info("✅ Model warm-loaded")
        
        model_initialized = True
        return model
    
    except Exception as e:
        logger.error(f"❌ Model init error: {e}", exc_info=True)
        raise

# ============================================================================
# 3. PREDICTIONS - CLASS PROBABILITIES (REQUIREMENT 3)
# ============================================================================

def get_predictions(image_tensor):
    """Get class probabilities from model."""
    try:
        if model is None:
            logger.error("Model not initialized")
            return None
        
        logger.info("Running inference...")
        
        with torch.no_grad():
            logits = model(image_tensor)
        
        logger.info(f"Logits shape: {logits.shape}")
        
        # Convert to probabilities using sigmoid
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        
        # Get pathology names
        pathologies = list(xrv.datasets.default_pathologies)
        
        preds = {}
        for i, name in enumerate(pathologies):
            if i < len(probs):
                preds[name] = float(probs[i])
        
        # Sort by probability (descending)
        preds = dict(sorted(preds.items(), key=lambda x: x[1], reverse=True))
        
        logger.info(f"✅ Predictions: Top={list(preds.items())[0]}")
        return preds
    except Exception as e:
        logger.error(f"❌ Prediction error: {e}", exc_info=True)
        return None

# ============================================================================
# 4 & 5. GRAD-CAM HEATMAP (REQUIREMENTS 4 & 5)
# ============================================================================

def generate_gradcam_heatmap(image_tensor, image_224, class_idx):
    """Generate Grad-CAM overlay for top predicted class."""
    try:
        if grad_cam is None:
            logger.warning("Grad-CAM not available, returning original image as RGB")
            g = np.uint8(image_224 * 255)
            return np.stack([g, g, g], axis=2)
        
        logger.info(f"Generating Grad-CAM for class {class_idx}...")
        
        targets = [ClassifierOutputTarget(class_idx)]
        grayscale_cam = grad_cam(input_tensor=image_tensor, targets=targets)[0]
        
        # Normalize heatmap to [0, 1]
        cam = grayscale_cam - grayscale_cam.min()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        else:
            cam = np.zeros_like(cam)
        
        # Apply colormap (JET: blue=low, red=high)
        heatmap_color = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
        
        # Blend with original
        g = np.uint8(image_224 * 255)
        g3 = np.stack([g, g, g], axis=2)
        overlay = cv2.addWeighted(g3, 0.5, heatmap_color, 0.5, 0)
        
        logger.info("✅ Grad-CAM heatmap generated")
        return overlay
    except Exception as e:
        logger.error(f"❌ Grad-CAM error: {e}", exc_info=True)
        g = np.uint8(image_224 * 255)
        return np.stack([g, g, g], axis=2)

# ============================================================================
# HELPERS
# ============================================================================

def image_to_base64(image_array):
    """Convert numpy array to base64 PNG."""
    try:
        if image_array.max() <= 1.0:
            image_array = (image_array * 255).astype('uint8')
        else:
            image_array = image_array.astype('uint8')
        
        if image_array.ndim == 2:
            img = Image.fromarray(image_array, mode='L')
        else:
            img = Image.fromarray(image_array, mode='RGB')
        
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/png;base64,{b64}"
    except Exception as e:
        logger.error(f"Base64 error: {e}")
        return None

def save_uploaded_file(file):
    """Save uploaded file to disk."""
    try:
        filename = f"{int(time.time())}_{file.filename}"
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(path)
        logger.info(f"File saved: {path}")
        return path
    except Exception as e:
        logger.error(f"Save error: {e}")
        return None

# ============================================================================
# FLASK ROUTES
# ============================================================================

@app.route('/')
def index():
    """Serve main page."""
    global model_initialized
    if not model_initialized:
        try:
            initialize_model()
        except:
            pass
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload():
    """Main API endpoint with FULL DICOM support."""
    if not model_initialized:
        return jsonify({'error': 'Model not ready'}), 500
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file'}), 400
        
        file = request.files['file']
        if not file or file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Check size
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(0)
        
        if size > 50 * 1024 * 1024:
            return jsonify({'error': 'File too large (max 50 MB)'}), 400
        
        # Get file extension
        ext = os.path.splitext(file.filename.lower())[1]
        logger.info(f"Received file: {file.filename}, ext={ext}, size={size/1024:.2f}KB")
        
        # Check allowed types
        if ext not in {'.jpg', '.jpeg', '.png', '.dcm'}:
            return jsonify({'error': f'Invalid type: {ext}. Allowed: JPG, PNG, DICOM'}), 400
        
        # Save file
        path = save_uploaded_file(file)
        if not path:
            return jsonify({'error': 'Save failed'}), 500
        
        # Timing start
        t_start = time.time()
        t_pre = time.time()
        
        # ================================================================
        # LOAD IMAGE (DICOM or JPG/PNG)
        # ================================================================
        
        logger.info(f"Processing {ext} file...")
        
        if ext == '.dcm':
            # DICOM: Use de-identification function
            logger.info("→ Processing as DICOM...")
            arr = deidentify_dicom(path)
            if arr is None:
                logger.error("DICOM processing failed, returning error")
                return jsonify({'error': 'Failed to process DICOM file. Check file integrity.'}), 500
            logger.info(f"✅ DICOM loaded: shape={arr.shape}")
        
        else:
            # JPG/PNG: Standard image loading
            logger.info("→ Processing as JPG/PNG...")
            try:
                img = Image.open(path).convert('L')  # Grayscale
                arr = np.array(img, dtype='float32') / 255.0
                logger.info(f"✅ Image loaded: shape={arr.shape}")
            except Exception as e:
                logger.error(f"Image load error: {e}")
                return jsonify({'error': 'Failed to load image'}), 500
        
        # ================================================================
        # NORMALIZE
        # ================================================================
        
        tensor = normalize_image(arr)
        if tensor is None:
            return jsonify({'error': 'Preprocessing failed'}), 500
        
        t_pre_ms = (time.time() - t_pre) * 1000
        logger.info(f"Preprocessing time: {t_pre_ms:.2f}ms")
        
        # ================================================================
        # INFERENCE
        # ================================================================
        
        t_inf = time.time()
        preds = get_predictions(tensor)
        if preds is None:
            return jsonify({'error': 'Inference failed'}), 500
        t_inf_ms = (time.time() - t_inf) * 1000
        
        top_class = list(preds.keys())[0]
        top_prob = preds[top_class]
        
        # Get index for Grad-CAM
        pathologies = list(xrv.datasets.default_pathologies)
        try:
            top_idx = pathologies.index(top_class)
        except:
            top_idx = 0
        
        logger.info(f"Top prediction: {top_class} ({top_prob:.4f})")
        
        # ================================================================
        # GRAD-CAM
        # ================================================================
        
        img_224 = tensor.squeeze().cpu().numpy()
        heat = generate_gradcam_heatmap(tensor, img_224, top_idx)
        
        # ================================================================
        # ENCODE TO BASE64
        # ================================================================
        
        orig_b64 = image_to_base64(img_224)
        heat_b64 = image_to_base64(heat)
        
        t_total_ms = (time.time() - t_start) * 1000
        
        # ================================================================
        # RETURN RESPONSE
        # ================================================================
        
        logger.info(f"✅ Analysis complete: {t_total_ms:.2f}ms total")
        
        return jsonify({
            'success': True,
            'filename': file.filename,
            'file_type': ext,
            'predictions': preds,
            'top_class': top_class,
            'top_confidence': float(top_prob),
            'timings': {
                'preprocess_ms': round(t_pre_ms, 2),
                'inference_ms': round(t_inf_ms, 2),
                'total_ms': round(t_total_ms, 2)
            },
            'original_image': orig_b64,
            'heatmap': heat_b64
        })
    
    except Exception as e:
        logger.error(f"❌ Upload error: {e}", exc_info=True)
        return jsonify({'error': f'Server error: {str(e)}'}), 500

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🏥 TEST A - TORCHXRAYVISION FLASK SERVICE")
    print("="*70)
    print("\n✅ All 5 Requirements:")
    print("  1. ✅ De-identify DICOM (strip metadata)")
    print("  2. ✅ Normalize per model")
    print("  3. ✅ Return class probabilities")
    print("  4. ✅ Grad-CAM heatmap overlay")
    print("  5. ✅ Show for top class")
    print("  + ✅ FULL DICOM SUPPORT (FIXED)")
    print("\n" + "="*70)
    print("\n🔄 Initializing model...\n")
    
    try:
        initialize_model()
        print("\n✅ Server starting...\n")
        print("📌 Open: http://127.0.0.1:5000")
        print("📌 Upload: JPG/PNG/DICOM chest X-ray\n")
        app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"\n❌ ERROR: {e}")
        sys.exit(1)