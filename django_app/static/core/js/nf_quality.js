(function () {
    const body = document.body;
    if (!body) {
        return;
    }

    function csrfToken() {
        const cookie = document.cookie
            .split(";")
            .map((item) => item.trim())
            .find((item) => item.startsWith("csrftoken="));
        return cookie ? decodeURIComponent(cookie.split("=")[1]) : "";
    }

    function readStore(key) {
        try {
            return window.localStorage.getItem(key);
        } catch (err) {
            return null;
        }
    }

    function writeStore(key, value) {
        try {
            window.localStorage.setItem(key, value);
        } catch (err) {
            /* private mode or quota - ignore */
        }
    }

    // --- "I need help" button --------------------------------------------
    const helpButton = document.querySelector("[data-help-alert]");
    const helpFeedback = document.querySelector("[data-help-feedback]");
    if (helpButton && body.dataset.helpAlertUrl) {
        helpButton.addEventListener("click", async () => {
            helpButton.disabled = true;
            let payload = null;
            try {
                const response = await fetch(body.dataset.helpAlertUrl, {
                    method: "POST",
                    credentials: "same-origin",
                    headers: { "X-CSRFToken": csrfToken() },
                });
                payload = await response.json();
            } catch (err) {
                payload = null;
            }
            if (helpFeedback) {
                if (payload && payload.ok) {
                    const name = payload.contact_name || "your caregiver";
                    const number = payload.contact_number ? ` on ${payload.contact_number}` : "";
                    helpFeedback.textContent = `A caregiver alert was raised. You can also contact ${name}${number}.`;
                } else {
                    helpFeedback.textContent = "Could not raise the alert. Please contact a caregiver directly.";
                }
                helpFeedback.hidden = false;
            }
            helpButton.disabled = false;
        });
    }

    // --- Full-screen reminder takeover ----------------------------------
    const takeover = document.querySelector("[data-reminder-takeover]");
    const dueUrl = body.dataset.remindersDueUrl;
    if (takeover && dueUrl) {
        const kindNode = takeover.querySelector("[data-reminder-kind]");
        const titleNode = takeover.querySelector("[data-reminder-title]");
        const timeNode = takeover.querySelector("[data-reminder-time]");
        const notesNode = takeover.querySelector("[data-reminder-notes]");
        const doneButton = takeover.querySelector("[data-reminder-done]");
        const snoozeButton = takeover.querySelector("[data-reminder-snooze]");
        const toggleTemplate = body.dataset.reminderToggleUrl || "";
        const handledKey = "nfRemindersHandled";
        const snoozeMs = 10 * 60 * 1000;
        let current = null;

        const loadHandled = () => {
            try {
                return JSON.parse(readStore(handledKey) || "{}") || {};
            } catch (err) {
                return {};
            }
        };
        const isHandled = (id) => {
            const until = loadHandled()[String(id)];
            return until === "done" || (typeof until === "number" && Date.now() < until);
        };
        const setHandled = (id, value) => {
            const map = loadHandled();
            map[String(id)] = value;
            writeStore(handledKey, JSON.stringify(map));
        };

        const hide = () => {
            takeover.hidden = true;
            current = null;
        };
        const show = (reminder) => {
            current = reminder;
            kindNode.textContent = reminder.reminder_type_label || "Reminder";
            titleNode.textContent = reminder.title || "It is time for a reminder";
            timeNode.textContent = reminder.time_label || "";
            notesNode.textContent = reminder.notes || "";
            takeover.hidden = false;
        };

        doneButton.addEventListener("click", async () => {
            if (!current) {
                return;
            }
            if (toggleTemplate) {
                try {
                    await fetch(toggleTemplate.replace(/0\/toggle\/$/, current.id + "/toggle/"), {
                        method: "POST",
                        credentials: "same-origin",
                        headers: { "X-CSRFToken": csrfToken() },
                    });
                } catch (err) {
                    /* leave it for the reminders page */
                }
            }
            setHandled(current.id, "done");
            hide();
        });

        snoozeButton.addEventListener("click", () => {
            if (current) {
                setHandled(current.id, Date.now() + snoozeMs);
            }
            hide();
        });

        const poll = async () => {
            if (!takeover.hidden) {
                return;
            }
            let payload = null;
            try {
                const response = await fetch(dueUrl, { credentials: "same-origin" });
                payload = await response.json();
            } catch (err) {
                return;
            }
            if (!payload || !payload.ok || !Array.isArray(payload.reminders)) {
                return;
            }
            const next = payload.reminders.find(
                (reminder) => reminder && reminder.id && !reminder.is_completed && !isHandled(reminder.id)
            );
            if (next) {
                show(next);
            }
        };

        poll();
        window.setInterval(poll, 30000);
    }
})();
