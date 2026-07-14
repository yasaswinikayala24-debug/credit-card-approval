/**
 * Credit Card Approval Prediction — Frontend Interactivity
 * =========================================================
 */

document.addEventListener("DOMContentLoaded", function () {

    const form = document.getElementById("predict-form");
    const submitBtn = document.getElementById("submit-btn");
    const btnText = submitBtn?.querySelector(".btn-text");
    const btnLoader = submitBtn?.querySelector(".btn-loader");
    const resultBox = document.getElementById("result-box");

    // ── Loading Spinner on Submit ──────────────────────────
    if (form && submitBtn) {
        form.addEventListener("submit", function (e) {
            // Basic validation check
            const inputs = form.querySelectorAll("input[required]");
            let allValid = true;

            inputs.forEach(function (input) {
                if (!input.value || input.value.trim() === "") {
                    input.classList.add("invalid");
                    input.classList.remove("valid");
                    allValid = false;
                } else {
                    input.classList.remove("invalid");
                    input.classList.add("valid");
                }
            });

            if (!allValid) {
                e.preventDefault();
                return;
            }

            // Show loading state
            if (btnText) btnText.style.display = "none";
            if (btnLoader) btnLoader.style.display = "flex";
            submitBtn.disabled = true;
            submitBtn.style.opacity = "0.8";
        });
    }

    // ── Real-time Input Validation ────────────────────────
    const numberInputs = form?.querySelectorAll('input[type="number"]');
    if (numberInputs) {
        numberInputs.forEach(function (input) {
            input.addEventListener("input", function () {
                const val = this.value.trim();
                const min = parseFloat(this.min);
                const max = parseFloat(this.max);

                if (val === "") {
                    this.classList.remove("valid", "invalid");
                    return;
                }

                const num = parseFloat(val);
                if (isNaN(num) || (min && num < min) || (max && num > max)) {
                    this.classList.add("invalid");
                    this.classList.remove("valid");
                } else {
                    this.classList.add("valid");
                    this.classList.remove("invalid");
                }
            });
        });
    }

    // ── Smooth Scroll to Result ───────────────────────────
    if (resultBox) {
        setTimeout(function () {
            resultBox.scrollIntoView({
                behavior: "smooth",
                block: "center"
            });
        }, 300);
    }

    // ── Field Focus Animations ────────────────────────────
    const allFields = document.querySelectorAll("input, select");
    allFields.forEach(function (field) {
        field.addEventListener("focus", function () {
            const group = this.closest(".field-group");
            if (group) {
                group.style.transform = "translateY(-1px)";
                group.style.transition = "transform 0.2s ease";
            }
        });

        field.addEventListener("blur", function () {
            const group = this.closest(".field-group");
            if (group) {
                group.style.transform = "translateY(0)";
            }
        });
    });

    console.log("💳 Credit Card Approval Prediction System — Loaded");
});