(function () {
  "use strict";

  // Drag & drop endoscopic image uploader + live AJAX inference
  const dropzone = document.getElementById("endoscopy-dropzone");
  const fileInput = document.getElementById("id_image");
  const previewContainer = document.getElementById("image-preview-box");
  const previewImg = document.getElementById("image-preview-el");
  const fileNameLabel = document.getElementById("selected-file-name");
  const analyzeForm = document.getElementById("analyze-form");
  const submitBtn = document.getElementById("analyze-submit-btn");
  const resultPanel = document.getElementById("live-result-panel");
  const errorBox = document.getElementById("analyze-error-box");

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", function () {
      fileInput.click();
    });

    dropzone.addEventListener("dragover", function (e) {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });

    dropzone.addEventListener("dragleave", function () {
      dropzone.classList.remove("dragover");
    });

    dropzone.addEventListener("drop", function (e) {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        fileInput.files = e.dataTransfer.files;
        showFilePreview(e.dataTransfer.files[0]);
      }
    });

    fileInput.addEventListener("change", function () {
      if (fileInput.files && fileInput.files.length > 0) {
        showFilePreview(fileInput.files[0]);
      }
    });
  }

  function showFilePreview(file) {
    if (!previewContainer || !previewImg) return;
    const reader = new FileReader();
    reader.onload = function (ev) {
      previewImg.src = ev.target.result;
      previewContainer.style.display = "block";
    };
    reader.readAsDataURL(file);
    if (fileNameLabel) {
      fileNameLabel.textContent = file.name + " (" + Math.round(file.size / 1024) + " KB)";
    }
  }

  if (analyzeForm && resultPanel) {
    analyzeForm.addEventListener("submit", async function (e) {
      e.preventDefault();
      if (errorBox) {
        errorBox.style.display = "none";
        errorBox.textContent = "";
      }
      if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
        if (errorBox) {
          errorBox.style.display = "block";
          errorBox.textContent = "Please select an endoscopic image file before running analysis.";
        }
        return;
      }

      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Running EfficientNet-B0 & Anchoring Block...";
      }

      try {
        const formData = new FormData(analyzeForm);
        const resp = await fetch(analyzeForm.action, {
          method: "POST",
          body: formData,
          headers: { "X-Requested-With": "XMLHttpRequest" },
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.error || "Analysis failed.");
        }
        renderLiveResult(data);
      } catch (err) {
        if (errorBox) {
          errorBox.style.display = "block";
          errorBox.textContent = err.message;
        }
      } finally {
        if (submitBtn) {
          submitBtn.disabled = false;
          submitBtn.textContent = "Classify & Anchor on Blockchain";
        }
      }
    });
  }

  function renderLiveResult(data) {
    if (!resultPanel) return;
    resultPanel.style.display = "block";

    const entries = Object.entries(data.probabilities || {}).sort((a, b) => b[1] - a[1]);
    const barsHtml = entries
      .map(function ([cls, prob]) {
        const pct = (prob * 100).toFixed(2);
        return (
          '<div class="prob-row">' +
          '<div class="prob-header"><span>' + escapeHtml(cls) + "</span><span>" + pct + "%</span></div>" +
          '<div class="prob-track"><div class="prob-fill" style="width:' + pct + '%"></div></div>' +
          "</div>"
        );
      })
      .join("");

    const gradcamHtml = data.gradcam_url
      ? '<div><div class="kpi-label" style="margin-bottom:6px;">Grad-CAM Attention Map</div><img src="' +
        escapeHtml(data.gradcam_url) +
        '" class="preview-img" alt="Grad-CAM Overlay"/></div>'
      : "";

    resultPanel.innerHTML =
      '<div class="card-header"><h2>Diagnostic Result: ' +
      escapeHtml(data.case_code) +
      '</h2><span class="badge badge-ok">Block #' +
      escapeHtml(String(data.blockchain_block_index)) +
      " Anchored</span></div>" +
      '<div class="grid-2">' +
      '<div>' +
      '<div class="kpi-label">Predicted Class</div>' +
      '<div class="kpi-value" style="font-size:24px;margin-bottom:6px;">' +
      escapeHtml(data.predicted_class) +
      "</div>" +
      '<div class="kpi-sub" style="margin-bottom:16px;">Softmax Confidence: <strong>' +
      (data.confidence * 100).toFixed(2) +
      "%</strong> (Patient Ref: " +
      escapeHtml(data.patient_ref) +
      ")</div>" +
      barsHtml +
      '<div class="mono" style="margin-top:14px;padding:10px;background:#f8fafc;border-radius:8px;word-break:break-all;">' +
      "<strong>Image SHA-256:</strong> " + escapeHtml(data.image_sha256) + "<br>" +
      "<strong>Block Hash:</strong> " + escapeHtml(data.blockchain_tx_hash) +
      "</div>" +
      '<div style="margin-top:14px;"><a class="btn btn-primary" href="' +
      escapeHtml(data.detail_url) +
      '">Open Full Clinical Record & Review</a></div>' +
      "</div>" +
      gradcamHtml +
      "</div>";
  }

  // Blockchain verify button
  const verifyBtn = document.getElementById("verify-chain-btn");
  const verifyBanner = document.getElementById("verify-result-banner");
  if (verifyBtn && verifyBanner) {
    verifyBtn.addEventListener("click", async function () {
      const url = verifyBtn.getAttribute("data-verify-url");
      const csrf = verifyBtn.getAttribute("data-csrf");
      verifyBtn.disabled = true;
      verifyBtn.textContent = "Verifying SHA-256 Chain & Disk Files...";
      try {
        const resp = await fetch(url, {
          method: "POST",
          headers: { "X-CSRFToken": csrf },
        });
        const res = await resp.json();
        verifyBanner.style.display = "block";
        if (res.is_valid) {
          verifyBanner.className = "alert alert-success";
          verifyBanner.textContent =
            "VERIFIED: All " +
            res.total_blocks +
            " blocks and " +
            res.verified_records +
            " linked clinical records/images passed SHA-256 + HMAC integrity checks.";
        } else {
          verifyBanner.className = "alert alert-error";
          verifyBanner.textContent =
            "INTEGRITY ALERT: Detected " +
            res.issues.length +
            " issue(s): " +
            JSON.stringify(res.issues);
        }
      } catch (err) {
        verifyBanner.style.display = "block";
        verifyBanner.className = "alert alert-error";
        verifyBanner.textContent = "Verification request failed: " + err.message;
      } finally {
        verifyBtn.disabled = false;
        verifyBtn.textContent = "Verify Entire Ledger & File Integrity";
      }
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
})();
