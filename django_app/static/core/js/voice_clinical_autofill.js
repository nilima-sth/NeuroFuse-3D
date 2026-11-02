/* Fetches a selected patient's stored age/sex/MMSE and, for imported ADReSS
   demo patients, their paired recording + transcript -- so a clinician never
   retypes information NeuroFuse already has on file. */
(function () {
    "use strict";

    function setValue(id, value) {
        const el = document.getElementById(id);
        if (!el || value === undefined || value === null || value === "") return false;
        el.value = String(value);
        el.dispatchEvent(new Event("change", { bubbles: true }));
        return true;
    }

    function init() {
        const form = document.getElementById("voice-form");
        if (!form) return;
        const patientSelect = document.getElementById("id_patient");
        if (!patientSelect) return;

        const urlTemplate = form.dataset.clinicalUrlTemplate;
        const coverageNote = document.getElementById("voice-clinical-coverage");
        const inputsHint = document.getElementById("voice-inputs-hint");
        const matchedSample = document.getElementById("voice-matched-sample");
        const matchedSampleText = document.getElementById("voice-matched-sample-text");
        const matchedSampleClear = document.getElementById("voice-matched-sample-clear");
        const demoPicker = document.getElementById("voice-demo-picker");
        const patientDemoFlag = document.getElementById("id_patient_demo_voice");
        const transcriptInput = document.getElementById("id_transcript");
        const fileInput = document.getElementById("id_voice_sample");
        const recorderControls = document.querySelector(".nf-recorder");

        function clearMatchedSample() {
            if (matchedSample) matchedSample.hidden = true;
            if (patientDemoFlag) patientDemoFlag.value = "";
            if (recorderControls) recorderControls.hidden = false;
            if (demoPicker) demoPicker.hidden = false;
        }

        if (matchedSampleClear) {
            matchedSampleClear.addEventListener("click", () => {
                clearMatchedSample();
                if (transcriptInput) transcriptInput.value = "";
            });
        }
        if (fileInput) {
            fileInput.addEventListener("change", () => {
                if (fileInput.files && fileInput.files.length) clearMatchedSample();
            });
        }

        async function loadClinicalContext(patientId) {
            clearMatchedSample();
            if (!patientId) {
                coverageNote.textContent = "Select a patient to check stored clinical information";
                return;
            }
            coverageNote.textContent = "Checking stored clinical information…";
            const url = urlTemplate.replace("999999", patientId);
            let data;
            try {
                const response = await fetch(url, { headers: { "X-Requested-With": "XMLHttpRequest" } });
                if (!response.ok) throw new Error("request failed");
                data = await response.json();
            } catch (err) {
                coverageNote.textContent = "Could not load stored clinical information";
                return;
            }

            let filled = 0;
            if (setValue("id_age", data.age)) filled += 1;
            if (setValue("id_gender", data.gender)) filled += 1;
            if (setValue("id_mmse", data.mmse)) filled += 1;
            coverageNote.textContent = "Clinical inputs: " + data.available_count + "/" + data.total_fields + " available";
            if (inputsHint) inputsHint.textContent = "Clinical inputs: " + data.available_count + "/" + data.total_fields + " available";

            if (data.demo_recording_available) {
                matchedSampleText.textContent = "Using this patient's recorded sample (" + data.demo_recording_name + ")";
                matchedSample.hidden = false;
                if (recorderControls) recorderControls.hidden = true;
                if (demoPicker) demoPicker.hidden = true;
                if (patientDemoFlag) patientDemoFlag.value = "on";
                if (transcriptInput && data.demo_transcript_text) {
                    transcriptInput.value = data.demo_transcript_text;
                }
            }
        }

        patientSelect.addEventListener("change", () => loadClinicalContext(patientSelect.value));
        if (patientSelect.value) loadClinicalContext(patientSelect.value);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
