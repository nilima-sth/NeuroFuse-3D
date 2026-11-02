(function () {
    const root = document.querySelector("[data-memory-assistant-root]");
    if (!root) {
        return;
    }

    const overlay = root.querySelector("[data-assistant-overlay]");
    const openButton = root.querySelector("[data-assistant-open]");
    const closeButton = root.querySelector("[data-assistant-close]");
    const alertBadge = root.querySelector("[data-assistant-alert-badge]");
    const disclaimerNode = root.querySelector("[data-assistant-disclaimer]");
    const todayNode = root.querySelector("[data-assistant-today]");
    const quickActionsNode = root.querySelector("[data-assistant-quick-actions]");
    const messagesNode = root.querySelector("[data-assistant-messages]");
    const feedbackNode = root.querySelector("[data-assistant-feedback]");
    const chatForm = root.querySelector("[data-chat-form]");
    const chatInput = root.querySelector("[data-chat-input]");
    const micButton = root.querySelector("[data-assistant-mic]");
    const speakToggleButton = root.querySelector("[data-assistant-speak-toggle]");
    const summaryNode = root.querySelector("[data-memory-summary]");
    const trendNode = root.querySelector("[data-trend-summary]");
    const contactNode = root.querySelector("[data-contact-list]");
    const locationNode = root.querySelector("[data-location-list]");
    const accessNoteNode = root.querySelector("[data-assistant-access-note]");
    const reminderListNode = root.querySelector("[data-reminder-list]");
    const appointmentListNode = root.querySelector("[data-appointment-list]");
    const doctorListNode = root.querySelector("[data-doctor-list]");
    const healthNoteListNode = root.querySelector("[data-health-note-list]");
    const memoryResultsNode = root.querySelector("[data-memory-results]");
    const gameResultsNode = root.querySelector("[data-game-results]");
    const alertListNode = root.querySelector("[data-alert-list]");
    const reminderForm = root.querySelector("[data-reminder-form]");
    const appointmentForm = root.querySelector("[data-appointment-form]");
    const doctorForm = root.querySelector("[data-doctor-form]");
    const profileForm = root.querySelector("[data-profile-form]");
    const healthNoteForm = root.querySelector("[data-health-note-form]");
    const tabButtons = Array.from(root.querySelectorAll("[data-panel-target]"));
    const panels = Array.from(root.querySelectorAll("[data-panel]"));
    const authOnlyElements = Array.from(root.querySelectorAll("[data-auth-only]"));
    const pageShouldAutoOpen = document.body.dataset.memoryAssistantPage === "true";

    const endpoints = {
        state: "/memory-assistant/state/",
        message: "/memory-assistant/message/",
        action: "/memory-assistant/action/",
        profile: "/memory-assistant/profile/",
        reminders: "/memory-assistant/reminders/",
        appointments: "/memory-assistant/appointments/",
        doctorVisits: "/memory-assistant/doctor-visits/",
        healthNotes: "/memory-assistant/health-notes/",
        reminderToggle: (id) => `/memory-assistant/reminders/${id}/toggle/`,
        alertResolve: (id) => `/memory-assistant/alerts/${id}/resolve/`,
    };

    const state = {
        activePanel: "overview",
        data: null,
        autoSpeak: false,
        isOpen: false,
        canManageCare: false,
        previousFocus: null,
    };

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition || null;
    let recognition = null;
    let isListening = false;

    function escapeHtml(value) {
        return String(value || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function getCsrfToken() {
        const cookie = document.cookie
            .split(";")
            .map((item) => item.trim())
            .find((item) => item.startsWith("csrftoken="));
        return cookie ? decodeURIComponent(cookie.split("=")[1]) : "";
    }

    function flattenErrors(errors) {
        if (!errors) {
            return "Something went wrong.";
        }
        if (Array.isArray(errors)) {
            return errors.join(" ");
        }

        const parts = [];
        Object.values(errors).forEach((value) => {
            if (Array.isArray(value)) {
                value.forEach((entry) => {
                    if (typeof entry === "string") {
                        parts.push(entry);
                    } else if (entry && entry.message) {
                        parts.push(entry.message);
                    }
                });
            }
        });
        return parts.join(" ") || "Something went wrong.";
    }

    function showFeedback(message, kind) {
        if (!message) {
            feedbackNode.classList.add("hidden");
            feedbackNode.textContent = "";
            feedbackNode.dataset.kind = "";
            return;
        }
        feedbackNode.textContent = message;
        feedbackNode.dataset.kind = kind || "info";
        feedbackNode.classList.remove("hidden");
    }

    function setActivePanel(panelName) {
        state.activePanel = panelName;
        tabButtons.forEach((button) => {
            const isActive = button.dataset.panelTarget === panelName;
            button.classList.toggle("is-active", isActive);
            button.setAttribute("aria-selected", String(isActive));
            button.tabIndex = isActive ? 0 : -1;
        });
        panels.forEach((panel) => {
            const isActive = panel.dataset.panel === panelName;
            panel.classList.toggle("is-active", isActive);
            panel.hidden = !isActive;
        });
    }

    function applyAccessState(data) {
        state.canManageCare = Boolean(data.can_manage_care);
        authOnlyElements.forEach((element) => {
            element.classList.toggle("hidden", !state.canManageCare);
        });

        if (!state.canManageCare) {
            setActivePanel("overview");
        }

        if (!accessNoteNode) {
            return;
        }

        if (state.canManageCare) {
            accessNoteNode.classList.add("hidden");
            accessNoteNode.innerHTML = "";
            return;
        }

        const loginUrl = data.login_url || "/login/";
        const lockMessage = data.lock_message || "Please log in to unlock the full care workspace.";
        accessNoteNode.innerHTML = `
            <div class="memory-access-note__content">
                <strong>Public assistant mode</strong>
                <p>${escapeHtml(lockMessage)}</p>
                <a class="memory-inline-link" href="${escapeHtml(loginUrl)}">Login To Unlock Care Tools</a>
            </div>
        `;
        accessNoteNode.classList.remove("hidden");
    }

    function renderEmptyState(message) {
        return `<div class="memory-empty-state">${escapeHtml(message)}</div>`;
    }

    function renderSummary(data) {
        const summary = data.memory_summary || {};
        const alertCount = data.alerts ? data.alerts.length : 0;
        const reminderCount = data.reminders ? data.reminders.filter((item) => !item.is_completed).length : 0;
        if (!data.can_manage_care) {
            summaryNode.innerHTML = `
                <div class="memory-summary-pill">
                    <span class="memory-summary-pill__label">Public chatbot</span>
                    <strong>Available now</strong>
                    <span>Ask about Alzheimer's disease, symptoms, warning signs, doctor visits, and MRI scans.</span>
                </div>
                <div class="memory-summary-pill">
                    <span class="memory-summary-pill__label">MRI page</span>
                    <strong>Open before login</strong>
                    <span>The MRI analysis page stays visible on the public side of the site.</span>
                </div>
                <div class="memory-summary-pill">
                    <span class="memory-summary-pill__label">After login</span>
                    <strong>Care tools unlock</strong>
                    <span>${escapeHtml(data.lock_message || "Login to save reminders, appointments, and care notes.")}</span>
                </div>
            `;
            return;
        }

        summaryNode.innerHTML = `
            <div class="memory-summary-pill">
                <span class="memory-summary-pill__label">Memory score</span>
                <strong>${escapeHtml(summary.scaled_score == null ? "No score" : `${summary.scaled_score}/10`)}</strong>
                <span>${escapeHtml(summary.label || "Start a few memory checks to build a baseline.")}</span>
            </div>
            <div class="memory-summary-pill">
                <span class="memory-summary-pill__label">Active reminders</span>
                <strong>${reminderCount}</strong>
                <span>Medicine, meal, sleep, routine, and visit reminders stay here.</span>
            </div>
            <div class="memory-summary-pill">
                <span class="memory-summary-pill__label">Active alerts</span>
                <strong>${alertCount}</strong>
                <span>Caregiver attention cues from repeated confusion or forgetfulness.</span>
            </div>
        `;
    }

    function renderTrendSummary(profile) {
        if (!state.canManageCare) {
            trendNode.innerHTML = `
                <div class="memory-metric-item">
                    <span class="memory-metric-item__label">Public help</span>
                    <strong>Alzheimer's FAQ</strong>
                </div>
                <div class="memory-metric-item">
                    <span class="memory-metric-item__label">Public help</span>
                    <strong>MRI explanation</strong>
                </div>
                <div class="memory-metric-item">
                    <span class="memory-metric-item__label">After login</span>
                    <strong>Reminder support</strong>
                </div>
                <div class="memory-metric-item">
                    <span class="memory-metric-item__label">After login</span>
                    <strong>Health history</strong>
                </div>
            `;
            return;
        }

        trendNode.innerHTML = `
            <div class="memory-metric-item">
                <span class="memory-metric-item__label">Forgetfulness flags</span>
                <strong>${escapeHtml(profile.repeated_forgetfulness_count)}</strong>
            </div>
            <div class="memory-metric-item">
                <span class="memory-metric-item__label">Confusion mentions</span>
                <strong>${escapeHtml(profile.confusion_count)}</strong>
            </div>
            <div class="memory-metric-item">
                <span class="memory-metric-item__label">Repeated questions</span>
                <strong>${escapeHtml(profile.repeated_question_count)}</strong>
            </div>
            <div class="memory-metric-item">
                <span class="memory-metric-item__label">Alert threshold</span>
                <strong>${escapeHtml(profile.alert_threshold)}</strong>
            </div>
        `;
    }

    function renderContacts(profile) {
        if (!state.canManageCare) {
            contactNode.innerHTML = renderEmptyState("Login to save caregiver, family, and doctor contact details for emergency access.");
            return;
        }

        const items = [];
        if (profile.caregiver_name || profile.caregiver_contact) {
            items.push({
                label: "Caregiver",
                name: profile.caregiver_name || "Not saved",
                value: profile.caregiver_contact || "No contact",
            });
        }
        if (profile.family_contact_name || profile.family_contact) {
            items.push({
                label: "Family",
                name: profile.family_contact_name || "Not saved",
                value: profile.family_contact || "No contact",
            });
        }
        if (profile.doctor_name || profile.doctor_contact) {
            items.push({
                label: "Doctor",
                name: profile.doctor_name || "Not saved",
                value: profile.doctor_contact || "No contact",
            });
        }

        if (!items.length) {
            contactNode.innerHTML = renderEmptyState("Add caregiver, family, and doctor contact details in the Care panel.");
            return;
        }

        contactNode.innerHTML = items
            .map((item) => {
                const href = item.value && item.value !== "No contact" ? `tel:${encodeURIComponent(item.value)}` : "";
                const action = href
                    ? `<a class="memory-inline-link" href="${href}">Call</a>`
                    : `<span class="memory-inline-muted">Save a number</span>`;
                return `
                    <div class="memory-link-row">
                        <div>
                            <strong>${escapeHtml(item.label)}</strong>
                            <span>${escapeHtml(item.name)}</span>
                            <small>${escapeHtml(item.value)}</small>
                        </div>
                        ${action}
                    </div>
                `;
            })
            .join("");
    }

    function renderLocations(profile) {
        if (!state.canManageCare) {
            locationNode.innerHTML = renderEmptyState("Login to save home, clinic, and hospital locations.");
            return;
        }

        const items = [];
        if (profile.home_address) {
            items.push({ label: "Home", value: profile.home_address });
        }
        if (profile.clinic_address) {
            items.push({ label: "Clinic", value: profile.clinic_address });
        }
        if (profile.hospital_address) {
            items.push({ label: "Hospital", value: profile.hospital_address });
        }

        if (!items.length) {
            locationNode.innerHTML = renderEmptyState("Save home, clinic, or hospital addresses in the Care panel.");
            return;
        }

        locationNode.innerHTML = items
            .map((item) => {
                const mapsUrl = `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(item.value)}`;
                return `
                    <div class="memory-link-row">
                        <div>
                            <strong>${escapeHtml(item.label)}</strong>
                            <span>${escapeHtml(item.value)}</span>
                        </div>
                        <a class="memory-inline-link" href="${mapsUrl}" rel="noreferrer noopener" target="_blank">Map</a>
                    </div>
                `;
            })
            .join("");
    }

    function renderQuickActions(actions) {
        quickActionsNode.innerHTML = actions
            .map(
                (action) => `
                    <button class="memory-quick-action" data-quick-action="${escapeHtml(action.id)}" type="button">
                        <i class="fas ${escapeHtml(action.icon)}" aria-hidden="true"></i>
                        <span>${escapeHtml(action.label)}</span>
                    </button>
                `
            )
            .join("");
    }

    function renderMessages(messages) {
        messagesNode.innerHTML = messages
            .map((message) => {
                const bubbleClass = message.role === "user" ? "is-user" : "is-bot";
                return `
                    <div class="memory-message ${bubbleClass}">
                        <div class="memory-message__bubble">
                            <p>${escapeHtml(message.message)}</p>
                            <div class="memory-message__meta">
                                <span>${escapeHtml(message.category)}</span>
                                <span>${escapeHtml(message.time_label)}</span>
                            </div>
                        </div>
                    </div>
                `;
            })
            .join("");
        messagesNode.scrollTop = messagesNode.scrollHeight;
    }

    function renderReminderList(reminders) {
        if (!reminders.length) {
            reminderListNode.innerHTML = renderEmptyState("No reminders saved yet.");
            return;
        }

        reminderListNode.innerHTML = reminders
            .map(
                (reminder) => `
                    <article class="memory-record-item ${reminder.is_completed ? "is-complete" : ""}">
                        <div class="memory-record-item__content">
                            <div class="memory-record-item__header">
                                <strong>${escapeHtml(reminder.title)}</strong>
                                <span>${escapeHtml(reminder.reminder_type_label)}</span>
                            </div>
                            <p>${escapeHtml(reminder.time_label)}</p>
                            ${reminder.notes ? `<small>${escapeHtml(reminder.notes)}</small>` : ""}
                        </div>
                        <button class="memory-inline-button" data-reminder-toggle="${reminder.id}" type="button">
                            ${reminder.is_completed ? "Restore" : "Done"}
                        </button>
                    </article>
                `
            )
            .join("");
    }

    function renderAppointmentList(appointments) {
        if (!appointments.length) {
            appointmentListNode.innerHTML = renderEmptyState("No appointments saved yet.");
            return;
        }
        appointmentListNode.innerHTML = appointments
            .map(
                (appointment) => `
                    <article class="memory-record-item">
                        <div class="memory-record-item__content">
                            <div class="memory-record-item__header">
                                <strong>${escapeHtml(appointment.patient_name)}</strong>
                                <span>${escapeHtml(appointment.status_label)}</span>
                            </div>
                            <p>${escapeHtml(appointment.appointment_date_label)} at ${escapeHtml(appointment.time_label)}</p>
                            <small>${escapeHtml(appointment.email)}</small>
                            ${appointment.notes ? `<small>${escapeHtml(appointment.notes)}</small>` : ""}
                        </div>
                    </article>
                `
            )
            .join("");
    }

    function renderDoctorList(visits) {
        if (!visits.length) {
            doctorListNode.innerHTML = renderEmptyState("No doctor visit details saved yet.");
            return;
        }
        doctorListNode.innerHTML = visits
            .map(
                (visit) => `
                    <article class="memory-record-item">
                        <div class="memory-record-item__content">
                            <div class="memory-record-item__header">
                                <strong>${escapeHtml(visit.doctor_name)}</strong>
                                <span>${escapeHtml(visit.visit_date_label)}</span>
                            </div>
                            <p>${escapeHtml(visit.advice || "No advice note saved.")}</p>
                            <small>Next check-up: ${escapeHtml(visit.next_checkup_label)}</small>
                            ${visit.notes ? `<small>${escapeHtml(visit.notes)}</small>` : ""}
                        </div>
                    </article>
                `
            )
            .join("");
    }

    function renderHealthNoteList(notes) {
        if (!notes.length) {
            healthNoteListNode.innerHTML = renderEmptyState("No health notes saved yet.");
            return;
        }
        healthNoteListNode.innerHTML = notes
            .map(
                (note) => `
                    <article class="memory-record-item">
                        <div class="memory-record-item__content">
                            <div class="memory-record-item__header">
                                <strong>${escapeHtml(note.title)}</strong>
                                <span>${escapeHtml(note.note_type_label)}</span>
                            </div>
                            <p>${escapeHtml(note.details)}</p>
                            <small>${escapeHtml(note.created_label)}</small>
                        </div>
                    </article>
                `
            )
            .join("");
    }

    function renderMemoryResults(results) {
        if (!results.length) {
            memoryResultsNode.innerHTML = renderEmptyState("No memory checks recorded yet.");
            return;
        }
        memoryResultsNode.innerHTML = results
            .map(
                (result) => `
                    <article class="memory-record-item">
                        <div class="memory-record-item__content">
                            <div class="memory-record-item__header">
                                <strong>${escapeHtml(result.test_type_label)}</strong>
                                <span>${result.is_correct ? "Correct" : "Monitor"}</span>
                            </div>
                            <p>${escapeHtml(result.prompt)}</p>
                            ${result.user_answer ? `<small>Reply: ${escapeHtml(result.user_answer)}</small>` : ""}
                            <small>${escapeHtml(result.created_label)}</small>
                        </div>
                    </article>
                `
            )
            .join("");
    }

    function renderGameResults(results) {
        if (!results.length) {
            gameResultsNode.innerHTML = renderEmptyState("No mini-game activity recorded yet.");
            return;
        }
        gameResultsNode.innerHTML = results
            .map(
                (result) => `
                    <article class="memory-record-item">
                        <div class="memory-record-item__content">
                            <div class="memory-record-item__header">
                                <strong>${escapeHtml(result.game_type_label)}</strong>
                                <span>${result.is_successful ? "Completed" : "Tried"}</span>
                            </div>
                            <p>${escapeHtml(result.challenge)}</p>
                            ${result.user_response ? `<small>Reply: ${escapeHtml(result.user_response)}</small>` : ""}
                            <small>${escapeHtml(result.created_label)}</small>
                        </div>
                    </article>
                `
            )
            .join("");
    }

    function renderAlertList(alerts) {
        if (!alerts.length) {
            alertListNode.innerHTML = renderEmptyState("No active alerts right now.");
            return;
        }
        alertListNode.innerHTML = alerts
            .map(
                (alert) => `
                    <article class="memory-record-item is-alert">
                        <div class="memory-record-item__content">
                            <div class="memory-record-item__header">
                                <strong>${escapeHtml(alert.alert_type_label)}</strong>
                                <span>${escapeHtml(alert.created_label)}</span>
                            </div>
                            <p>${escapeHtml(alert.message)}</p>
                        </div>
                        <button class="memory-inline-button" data-alert-resolve="${alert.id}" type="button">Resolve</button>
                    </article>
                `
            )
            .join("");
    }

    function fillForm(form, values) {
        if (!form || !values) {
            return;
        }
        Object.entries(values).forEach(([name, value]) => {
            const field = form.elements.namedItem(name);
            if (!field) {
                return;
            }
            if (field.type === "checkbox") {
                field.checked = Boolean(value);
            } else {
                field.value = value == null ? "" : value;
            }
        });
    }

    function hydrateForms(data) {
        fillForm(profileForm, data.profile);
        const appointmentDefaults = {
            patient_name: data.profile.patient_name || "",
        };
        fillForm(appointmentForm, appointmentDefaults);
        const doctorDefaults = {
            doctor_name: data.profile.doctor_name || "",
            next_checkup: data.profile.next_checkup || "",
        };
        fillForm(doctorForm, doctorDefaults);
    }

    function renderState(data, options) {
        state.data = data;
        applyAccessState(data);
        disclaimerNode.textContent = data.disclaimer;
        todayNode.textContent = data.today_label;
        renderQuickActions(data.quick_actions || []);
        renderMessages(data.messages || []);
        renderSummary(data);
        renderTrendSummary(data.profile || {});
        renderContacts(data.profile || {});
        renderLocations(data.profile || {});
        renderReminderList(data.reminders || []);
        renderAppointmentList(data.appointments || []);
        renderDoctorList(data.doctor_visits || []);
        renderHealthNoteList(data.health_notes || []);
        renderMemoryResults(data.memory_results || []);
        renderGameResults(data.game_results || []);
        renderAlertList(data.alerts || []);
        hydrateForms(data);

        if (alertBadge) {
            const count = (data.alerts || []).length;
            alertBadge.textContent = count;
            alertBadge.classList.toggle("hidden", count === 0);
        }

        if (options && options.speakLatest && state.autoSpeak && window.speechSynthesis) {
            const botMessages = (data.messages || []).filter((item) => item.role === "bot");
            const latest = botMessages[botMessages.length - 1];
            if (latest) {
                window.speechSynthesis.cancel();
                const utterance = new SpeechSynthesisUtterance(latest.message);
                utterance.rate = 0.95;
                utterance.pitch = 1;
                window.speechSynthesis.speak(utterance);
            }
        }
    }

    async function requestState(options) {
        const response = await fetch(endpoints.state, {
            headers: { "X-Requested-With": "XMLHttpRequest" },
        });
        if (!response.ok) {
            throw new Error("Could not load the assistant.");
        }
        const payload = await response.json();
        renderState(payload.state, options || {});
    }

    async function postForm(url, formData, options) {
        const response = await fetch(url, {
            method: "POST",
            headers: {
                "X-CSRFToken": getCsrfToken(),
                "X-Requested-With": "XMLHttpRequest",
            },
            body: formData,
        });
        let payload;
        try {
            payload = await response.json();
        } catch (_error) {
            throw new Error("The assistant returned an unexpected response. Please try again.");
        }
        if (!response.ok || !payload.ok) {
            throw new Error(flattenErrors(payload.errors));
        }
        renderState(payload.state, options || {});
        return payload;
    }

    function openAssistant() {
        state.previousFocus = document.activeElement;
        overlay.classList.remove("hidden");
        overlay.setAttribute("aria-hidden", "false");
        document.body.classList.add("memory-assistant-open");
        state.isOpen = true;
        requestState().catch((error) => showFeedback(error.message, "error"));
        window.setTimeout(() => chatInput.focus(), 80);
    }

    function closeAssistant() {
        overlay.classList.add("hidden");
        overlay.setAttribute("aria-hidden", "true");
        document.body.classList.remove("memory-assistant-open");
        state.isOpen = false;
        showFeedback("", "");
        if (state.previousFocus && typeof state.previousFocus.focus === "function") {
            state.previousFocus.focus();
        }
    }

    function initializeVoiceInput() {
        if (!SpeechRecognition) {
            micButton.disabled = true;
            micButton.title = "Voice input is not supported in this browser";
            return;
        }

        recognition = new SpeechRecognition();
        recognition.lang = "en-US";
        recognition.interimResults = false;
        recognition.maxAlternatives = 1;

        recognition.addEventListener("start", function () {
            isListening = true;
            micButton.classList.add("is-active");
            showFeedback("Listening...", "info");
        });

        recognition.addEventListener("end", function () {
            isListening = false;
            micButton.classList.remove("is-active");
            showFeedback("", "");
        });

        recognition.addEventListener("result", function (event) {
            const transcript = event.results[0][0].transcript;
            chatInput.value = transcript;
            chatForm.requestSubmit();
        });

        recognition.addEventListener("error", function () {
            showFeedback("Voice input did not come through. Please try again.", "error");
        });
    }

    openButton.addEventListener("click", openAssistant);
    closeButton.addEventListener("click", closeAssistant);

    overlay.addEventListener("click", function (event) {
        if (event.target === overlay) {
            closeAssistant();
        }
    });

    document.addEventListener("keydown", function (event) {
        if (event.key === "Escape" && state.isOpen) {
            closeAssistant();
        }
    });

    speakToggleButton.addEventListener("click", function () {
        state.autoSpeak = !state.autoSpeak;
        speakToggleButton.classList.toggle("is-active", state.autoSpeak);
        showFeedback(state.autoSpeak ? "Voice replies are on." : "Voice replies are off.", "info");
    });

    micButton.addEventListener("click", function () {
        if (!recognition) {
            showFeedback("Voice input is not available in this browser.", "error");
            return;
        }
        if (isListening) {
            recognition.stop();
            return;
        }
        recognition.start();
    });

    tabButtons.forEach((button) => {
        button.addEventListener("click", function () {
            setActivePanel(button.dataset.panelTarget);
        });
        button.addEventListener("keydown", function (event) {
            if (!["ArrowLeft", "ArrowRight"].includes(event.key)) {
                return;
            }
            const visibleTabs = tabButtons.filter((item) => !item.classList.contains("hidden"));
            const currentIndex = visibleTabs.indexOf(button);
            const direction = event.key === "ArrowRight" ? 1 : -1;
            const nextButton = visibleTabs[(currentIndex + direction + visibleTabs.length) % visibleTabs.length];
            nextButton.focus();
            setActivePanel(nextButton.dataset.panelTarget);
        });
    });

    quickActionsNode.addEventListener("click", function (event) {
        const button = event.target.closest("[data-quick-action]");
        if (!button) {
            return;
        }
        const formData = new FormData();
        formData.append("action", button.dataset.quickAction);
        showFeedback("", "");
        postForm(endpoints.action, formData, { speakLatest: true }).catch((error) => {
            showFeedback(error.message, "error");
        });
    });

    reminderListNode.addEventListener("click", function (event) {
        const button = event.target.closest("[data-reminder-toggle]");
        if (!button) {
            return;
        }
        postForm(endpoints.reminderToggle(button.dataset.reminderToggle), new FormData()).catch((error) => {
            showFeedback(error.message, "error");
        });
    });

    alertListNode.addEventListener("click", function (event) {
        const button = event.target.closest("[data-alert-resolve]");
        if (!button) {
            return;
        }
        postForm(endpoints.alertResolve(button.dataset.alertResolve), new FormData()).catch((error) => {
            showFeedback(error.message, "error");
        });
    });

    chatForm.addEventListener("submit", function (event) {
        event.preventDefault();
        const message = chatInput.value.trim();
        if (!message) {
            showFeedback("Please type a message first.", "error");
            return;
        }
        const formData = new FormData();
        formData.append("message", message);
        chatInput.value = "";
        showFeedback("", "");
        postForm(endpoints.message, formData, { speakLatest: true }).catch((error) => {
            showFeedback(error.message, "error");
        });
    });

    function bindFormSubmission(form, url, successMessage) {
        if (!form) {
            return;
        }
        form.addEventListener("submit", function (event) {
            event.preventDefault();
            showFeedback("", "");
            const submitButton = form.querySelector('button[type="submit"]');
            if (submitButton) {
                submitButton.disabled = true;
            }
            const formData = new FormData(form);
            const checkboxFields = form.querySelectorAll('input[type="checkbox"]');
            checkboxFields.forEach((checkbox) => {
                if (!checkbox.checked) {
                    formData.delete(checkbox.name);
                } else {
                    formData.set(checkbox.name, "on");
                }
            });
            postForm(url, formData)
                .then(function () {
                    form.reset();
                    if (state.data) {
                        hydrateForms(state.data);
                    }
                    showFeedback(successMessage, "success");
                })
                .catch((error) => {
                    showFeedback(error.message, "error");
                })
                .finally(function () {
                    if (submitButton) {
                        submitButton.disabled = false;
                    }
                });
        });
    }

    bindFormSubmission(reminderForm, endpoints.reminders, "Reminder saved.");
    bindFormSubmission(appointmentForm, endpoints.appointments, "Appointment saved.");
    bindFormSubmission(doctorForm, endpoints.doctorVisits, "Doctor log saved.");
    bindFormSubmission(profileForm, endpoints.profile, "Care profile saved.");
    bindFormSubmission(healthNoteForm, endpoints.healthNotes, "Health note saved.");

    initializeVoiceInput();
    const localNow = new Date();
    const todayIso = [
        localNow.getFullYear(),
        String(localNow.getMonth() + 1).padStart(2, "0"),
        String(localNow.getDate()).padStart(2, "0"),
    ].join("-");
    root.querySelectorAll('input[type="date"]').forEach((field) => {
        if (field.name === "appointment_date") {
            field.min = todayIso;
        }
        if (field.name === "visit_date") {
            field.max = todayIso;
        }
    });
    const reminderAtField = root.querySelector('input[name="reminder_at"]');
    if (reminderAtField) {
        reminderAtField.min = `${todayIso}T00:00`;
    }
    setActivePanel(state.activePanel);
    if (pageShouldAutoOpen) {
        openAssistant();
    } else {
        requestState().catch(function () {
            // Keep the launcher usable even if the first background load misses.
        });
    }
})();
