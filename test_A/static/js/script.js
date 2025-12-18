const uploadArea = document.getElementById("uploadArea");
const fileInput = document.getElementById("fileInput");
const resultsSection = document.getElementById("resultsSection");
const originalImageDisplay = document.getElementById("originalImageDisplay");
const heatmapImageDisplay = document.getElementById("heatmapImageDisplay");
const loadingSpinner = document.getElementById("loadingSpinner");
const predictionTable = document.getElementById("predictionTable");

console.log("✅ Script loaded");
console.log("Elements found:", {
  uploadArea: !!uploadArea,
  fileInput: !!fileInput,
  resultsSection: !!resultsSection,
  originalImageDisplay: !!originalImageDisplay,
  heatmapImageDisplay: !!heatmapImageDisplay,
  loadingSpinner: !!loadingSpinner,
  predictionTable: !!predictionTable
});

// ============================================================================
// FILE UPLOAD HANDLERS
// ============================================================================

document.getElementById("selectFileBtn").addEventListener("click", () => {
  fileInput.click();
  console.log("Select File button clicked");
});

uploadArea.addEventListener("click", () => {
  fileInput.click();
  console.log("Upload area clicked");
});

uploadArea.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadArea.style.borderColor = "#208fe5";
  uploadArea.style.backgroundColor = "rgba(32, 143, 229, 0.05)";
  console.log("Upload area drag over");
});

uploadArea.addEventListener("dragleave", () => {
  uploadArea.style.borderColor = "#ccc";
  uploadArea.style.backgroundColor = "transparent";
  console.log("Upload area drag leave");
});

uploadArea.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadArea.style.borderColor = "#ccc";
  uploadArea.style.backgroundColor = "transparent";

  const files = e.dataTransfer.files;
  if (files.length > 0) {
    fileInput.files = files;
    handleFileSelect(files[0]);
  }
  console.log("Upload area drop");
});

fileInput.addEventListener("change", (e) => {
  console.log("File input changed");
  if (e.target.files.length > 0) {
    handleFileSelect(e.target.files[0]);
  }
});

// ============================================================================
// FILE HANDLING
// ============================================================================

function handleFileSelect(file) {
  console.log("File selected:", file);

  const maxSize = 10 * 1024 * 1024;
  const allowedTypes = ["image/jpeg", "image/png"];

  if (!file) {
    showError("No file selected");
    return;
  }

  if (file.size > maxSize) {
    showError(`File too large. Maximum: 10 MB. Your file: ${(file.size / (1024 * 1024)).toFixed(2)} MB`);
    return;
  }

  if (!allowedTypes.includes(file.type) && !file.name.endsWith(".dcm")) {
    showError("Invalid file type. Please upload JPG, PNG, or DICOM file.");
    return;
  }

  console.log(`✓ File validated: ${file.name}`);
  uploadFile(file);
}

// ============================================================================
// FILE UPLOAD
// ============================================================================

function uploadFile(file) {
  console.log("Starting file upload:", file.name);

  const formData = new FormData();
  formData.append("file", file);

  loadingSpinner.style.display = "block";
  resultsSection.style.display = "none";

  console.log("📤 POST /api/upload");

  fetch("/api/upload", {
    method: "POST",
    body: formData,
  })
    .then((response) => {
      console.log("Response status:", response.status);

      if (!response.ok) {
        return response.json().then((data) => {
          throw new Error(data.error || `HTTP ${response.status}`);
        });
      }

      return response.json();
    })
    .then((data) => {
      console.log("✅ Analysis complete:", data);

      if (data.success) {
        displayResults(data);
      } else {
        showError(data.error || "Analysis failed");
      }
    })
    .catch((error) => {
      console.error("❌ Upload error:", error);
      showError(error.message || "Upload failed");
    })
    .finally(() => {
      loadingSpinner.style.display = "none";
    });
}

// ============================================================================
// RESULTS DISPLAY
// ============================================================================

function displayResults(data) {
  console.log("Displaying results...");

  resultsSection.style.display = "block";

  // File info
  document.getElementById("filename").textContent = data.filename;

  // Timings
  document.getElementById("preprocessTime").textContent = data.timings.preprocess_ms + " ms";
  document.getElementById("inferenceTime").textContent = data.timings.inference_ms + " ms";
  document.getElementById("totalTime").textContent = data.timings.total_ms + " ms";

  // Top prediction
  document.getElementById("topPathology").textContent = data.top_class;
  document.getElementById("topConfidence").textContent = (data.top_confidence * 100).toFixed(2) + "%";

  // Display images
  console.log("Checking images...");
  showImages(data);

  // Display predictions table
  console.log("Rendering predictions table");
  renderTable(data.predictions);

  console.log("✓ Results displayed");
}

// ============================================================================
// IMAGE DISPLAY
// ============================================================================

function showImages(data) {
  console.log("Showing images...");

  // Show container
  const imageViewer = document.querySelector(".image-viewer");
  if (imageViewer) {
    imageViewer.style.display = "flex";
    console.log("✅ Image viewer displayed");
  }

  // Original image
  if (data.original_image && data.original_image.length > 0) {
    console.log("✅ original_image exists:", data.original_image.substring(0, 50) + "...");

    originalImageDisplay.src = data.original_image;
    originalImageDisplay.style.display = "block";
    originalImageDisplay.style.width = "100%";
    originalImageDisplay.style.height = "auto";
    originalImageDisplay.style.maxWidth = "400px";

    originalImageDisplay.onload = () => {
      console.log("✅ Original image LOADED successfully");
    };
    originalImageDisplay.onerror = () => {
      console.error("❌ Original image FAILED to load");
    };

    console.log("✅ Original image src set");
  } else {
    console.warn("⚠️ No original image");
    originalImageDisplay.style.display = "none";
  }

  // Heatmap
  if (data.heatmap && data.heatmap.length > 0) {
    console.log("✅ heatmap exists:", data.heatmap.substring(0, 50) + "...");

    heatmapImageDisplay.src = data.heatmap;
    heatmapImageDisplay.style.display = "block";
    heatmapImageDisplay.style.width = "100%";
    heatmapImageDisplay.style.height = "auto";
    heatmapImageDisplay.style.maxWidth = "400px";

    heatmapImageDisplay.onload = () => {
      console.log("✅ Heatmap LOADED successfully");
    };
    heatmapImageDisplay.onerror = () => {
      console.error("❌ Heatmap FAILED to load");
    };

    console.log("✅ Heatmap src set");
  } else {
    console.warn("⚠️ No heatmap (non-critical)");
    heatmapImageDisplay.style.display = "none";
  }
}

// ============================================================================
// PREDICTIONS TABLE
// ============================================================================

function renderTable(predictions) {
  console.log("Rendering predictions table");

  const tbody = predictionTable.querySelector("tbody");
  tbody.innerHTML = "";

  const sorted = Object.entries(predictions).sort((a, b) => b[1] - a[1]);

  sorted.forEach(([pathology, prob]) => {
    const percentage = (prob * 100).toFixed(2);
    const barWidth = Math.min(prob * 100 * 10, 100);

    const row = tbody.insertRow();
    row.innerHTML = `
      <td style="font-weight: 600;">${pathology}</td>
      <td style="text-align: center;">${prob.toFixed(4)}</td>
      <td style="text-align: center;">${percentage}%</td>
      <td>
        <div class="progress-bar">
          <div class="progress-fill" style="width: ${barWidth}%;">
            ${percentage}%
          </div>
        </div>
      </td>
    `;
  });

  console.log("✓ Table rendered");
}

// ============================================================================
// ERROR HANDLING
// ============================================================================

function showError(message) {
  console.error("Error:", message);

  loadingSpinner.style.display = "none";
  resultsSection.style.display = "block";

  const errorDiv = document.createElement("div");
  errorDiv.style.cssText = `
    background-color: #ffebee;
    border-left: 4px solid #f44336;
    padding: 12px 16px;
    margin-bottom: 16px;
    border-radius: 4px;
    color: #c62828;
    font-weight: 500;
  `;
  errorDiv.textContent = "Error: " + message;

  resultsSection.insertBefore(errorDiv, resultsSection.firstChild);

  setTimeout(() => {
    errorDiv.remove();
  }, 5000);
}

console.log("✅ All functions loaded and ready");