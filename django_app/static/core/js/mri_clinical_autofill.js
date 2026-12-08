/* Fetches a selected patient's stored clinical values and demo-scan match,
   so a clinician never retypes data NeuroFuse already has on file. */
(function () {
    "use strict";

    function fieldValueId(name) {
        return "id_" + name;
    }

    function setFieldValue(name, value) {
        const el = document.getElementById(fieldValueId(name));
        if (!el) return false;
        if (value === undefined || value === null || value === "") return false;
        el.value = String(value);
        el.dispatchEvent(new Event("change", { bubbles: true }));
        return true;
    }

    function clearFieldValue(name) {
        const el = document.getElementById(fieldValueId(name));
        if (el) el.value = "";
    }

    function toggleOnFileNote(name, on) {
        const wrapper = document.querySelector('[data-clinical-field="' + name + '"]');
        if (!wrapper) return;
        const note = wrapper.querySelector("[data-onfile-note]");
        if (note) note.hidden = !on;
    }

    function init() {
        const form = document.getElementById("mri-form");
        if (!form) return;
        const patientSelect = document.getElementById("id_patient");

        const urlTemplate = form.dataset.clinicalUrlTemplate;
        const coverageBadge = document.getElementById("mri-clinical-coverage");
        const details = document.getElementById("mri-clinical-details");
        const matchedScan = document.getElementById("mri-matched-scan");
        const matchedScanText = document.getElementById("mri-matched-scan-text");
        const matchedScanClear = document.getElementById("mri-matched-scan-clear");
        const fileDrop = document.getElementById("mri-file-drop");
        const scanFileInput = document.getElementById("id_scan_file");
        const patientFixtureFlag = document.getElementById("id_patient_demo_fixture");
        const demoSelect = document.getElementById("id_demo_fixture");
        const fileTitle = document.getElementById("mri-file-drop-title");
        const scanStatus = document.getElementById("mri-scan-clinical-status");
        let requestVersion = 0;
        const csvFilled = new Map();

        const clinicalFieldNames = Array.from(document.querySelectorAll("[data-clinical-field]")).map(
            (el) => el.dataset.clinicalField
        );

        function clearMatchedScan() {
            matchedScan.hidden = true;
            if (patientFixtureFlag) patientFixtureFlag.value = "";
            fileDrop.hidden = false;
        }

        function restoreBeforeCsv() {
            csvFilled.forEach(({ before, after }, name) => {
                const field = document.getElementById(fieldValueId(name));
                if (field && field.value === after) field.value = before;
                toggleOnFileNote(name, false);
            });
            csvFilled.clear();
        }

        async function loadScan(filename) {
            const version = ++requestVersion;
            restoreBeforeCsv();
            if (!filename) {
                scanStatus.textContent = "";
                return;
            }
            const previous = new Map(clinicalFieldNames.map((name) => [name, document.getElementById(fieldValueId(name)).value]));
            scanStatus.textContent = "Checking aligned clinical CSV…";
            try {
                const response = await fetch(form.dataset.scanClinicalUrl + "?" + new URLSearchParams({ filename }), { cache: "no-store" });
                const data = await response.json();
                if (version !== requestVersion) return;
                scanStatus.textContent = data.message || "Could not load CSV values; enter them manually.";
                if (!response.ok || !data.matched) return;
                clinicalFieldNames.forEach((name) => {
                    const field = document.getElementById(fieldValueId(name));
                    if (field.value !== previous.get(name)) return;
                    const incoming = data.fields[name];
                    if (incoming === undefined || incoming === null || incoming === "") return;
                    const before = field.value;
                    // A clinician or patient-record value already on screen has
                    // priority. The scan-aligned row fills only missing inputs.
                    if (before !== "" && before !== "unknown") return;
                    field.value = String(incoming);
                    csvFilled.set(name, { before, after: field.value });
                    toggleOnFileNote(name, true);
                });
                const filled = clinicalFieldNames.filter((name) => {
                    const value = document.getElementById(fieldValueId(name)).value;
                    return value !== "" && value !== "unknown";
                }).length;
                coverageBadge.textContent = "Loaded " + filled + " of " + data.total_fields + " available clinical inputs — all editable";
                if (details) details.open = true;
            } catch (err) {
                if (version === requestVersion) scanStatus.textContent = "Could not load CSV values; enter them manually.";
            }
        }

        if (matchedScanClear) {
            matchedScanClear.addEventListener("click", () => {
                clearMatchedScan();
                if (scanFileInput) scanFileInput.value = "";
            });
        }
        if (scanFileInput) {
            scanFileInput.addEventListener("change", () => {
                const file = scanFileInput.files[0];
                fileTitle.textContent = file ? file.name + " (" + (file.size / 1024 / 1024).toFixed(1) + " MB)" : "Drop a NIfTI scan here";
                if (file) {
                    clearMatchedScan();
                    if (demoSelect) demoSelect.value = "";
                }
                loadScan(file ? file.name : "");
            });
            fileDrop.addEventListener("dragover", (event) => event.preventDefault());
            fileDrop.addEventListener("drop", (event) => {
                event.preventDefault();
                const files = event.dataTransfer.files;
                if (files.length !== 1 || !/\.nii(\.gz)?$/i.test(files[0].name)) {
                    scanStatus.textContent = "Drop one .nii or .nii.gz file, or use Choose file.";
                    return;
                }
                scanFileInput.files = files;
                scanFileInput.dispatchEvent(new Event("change", { bubbles: true }));
            });
        }
        if (demoSelect) {
            demoSelect.addEventListener("change", () => {
                if (demoSelect.value) {
                    scanFileInput.value = "";
                    fileTitle.textContent = "Drop a NIfTI scan here";
                    clearMatchedScan();
                }
                loadScan(demoSelect.value);
            });
        }

        async function loadClinicalContext(patientId) {
            const hasSelectedScan = scanFileInput && scanFileInput.files.length > 0;
            const version = ++requestVersion;
            if (!hasSelectedScan) {
                csvFilled.clear();
                clinicalFieldNames.forEach((name) => {
                    clearFieldValue(name);
                    toggleOnFileNote(name, false);
                });
                clearMatchedScan();
            } else {
                clearMatchedScan();
                scanStatus.textContent = "Scan-aligned inputs retained; patient-record values fill remaining blanks.";
            }

            if (!patientId) {
                coverageBadge.textContent = "Select a patient to check stored clinical inputs";
                if (details) details.open = false;
                return;
            }

            coverageBadge.textContent = "Checking stored clinical inputs…";
            const url = urlTemplate.replace("999999", patientId);
            let data;
            try {
                const response = await fetch(url, { headers: { "X-Requested-With": "XMLHttpRequest" } });
                if (!response.ok) throw new Error("request failed");
                data = await response.json();
                if (version !== requestVersion) return;
            } catch (err) {
                if (version !== requestVersion) return;
                coverageBadge.textContent = "Could not load stored clinical inputs";
                return;
            }

            let filled = 0;
            Object.entries(data.fields || {}).forEach(([name, value]) => {
                const field = document.getElementById(fieldValueId(name));
                if (hasSelectedScan && field && field.value !== "" && field.value !== "unknown") {
                    filled += 1;
                    return;
                }
                if (setFieldValue(name, value)) {
                    filled += 1;
                    toggleOnFileNote(name, true);
                }
            });
            if (hasSelectedScan) {
                filled = clinicalFieldNames.filter((name) => {
                    const value = document.getElementById(fieldValueId(name)).value;
                    return value !== "" && value !== "unknown";
                }).length;
            }
            coverageBadge.textContent = hasSelectedScan
                ? "Loaded " + filled + " of " + data.total_fields + " available clinical inputs"
                : "Loaded " + filled + " of " + data.total_fields + " clinical inputs from the patient record";

            if (data.demo_fixture_name && !hasSelectedScan) {
                matchedScanText.textContent = "Using this patient's matched demo scan (" + data.demo_fixture_name + ")";
                matchedScan.hidden = false;
                fileDrop.hidden = true;
                if (patientFixtureFlag) patientFixtureFlag.value = "on";
            }

            if (details) {
                details.open = filled > 0;
            }
        }

        if (patientSelect) {
            patientSelect.addEventListener("change", () => loadClinicalContext(patientSelect.value));
            if (patientSelect.value && form.dataset.bound !== "true") loadClinicalContext(patientSelect.value);
        }
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
