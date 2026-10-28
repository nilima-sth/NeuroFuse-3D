(function () {
    const body = document.body;
    if (!body || body.dataset.userAuthenticated !== "true") {
        return;
    }

    const dueUrl = body.dataset.remindersDueUrl;
    const remindersPageUrl = body.dataset.remindersPageUrl || "/reminders/";

    if (!dueUrl) {
        return;
    }

    const statusNodes = Array.from(document.querySelectorAll("[data-notification-status]"));
    const enableButtons = Array.from(document.querySelectorAll("[data-enable-notifications]"));
    const testButtons = Array.from(document.querySelectorAll("[data-test-notification]"));

    const storageKey = "mindfulCuratorNotifiedReminderIds";
    const pollIntervalMs = 30_000;

    function setStatus(message) {
        statusNodes.forEach((node) => {
            node.textContent = message;
        });
    }

    function canUseNotifications() {
        return "Notification" in window;
    }

    function permissionLabel() {
        if (!canUseNotifications()) {
            return "Browser notifications are not supported in this browser.";
        }
        if (Notification.permission === "granted") {
            return "Notifications are enabled.";
        }
        if (Notification.permission === "denied") {
            return "Notifications are blocked in your browser settings.";
        }
        return "Notifications are not enabled yet.";
    }

    function loadNotifiedMap() {
        try {
            const raw = window.localStorage.getItem(storageKey);
            const parsed = raw ? JSON.parse(raw) : null;
            if (!parsed || typeof parsed !== "object") {
                return {};
            }
            return parsed;
        } catch (_err) {
            return {};
        }
    }

    function saveNotifiedMap(map) {
        try {
            window.localStorage.setItem(storageKey, JSON.stringify(map));
        } catch (_err) {
            // Ignore storage failures (private mode, quota, etc).
        }
    }

    function pruneNotifiedMap(map) {
        const now = Date.now();
        const maxAgeMs = 7 * 24 * 60 * 60 * 1000;
        const entries = Object.entries(map)
            .map(([key, value]) => [key, Number(value)])
            .filter(([, value]) => Number.isFinite(value))
            .filter(([, value]) => now - value < maxAgeMs)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 300);

        const next = {};
        entries.forEach(([key, value]) => {
            next[key] = value;
        });
        return next;
    }

    function markNotified(reminderId) {
        const map = pruneNotifiedMap(loadNotifiedMap());
        map[String(reminderId)] = Date.now();
        saveNotifiedMap(map);
    }

    function hasNotified(reminderId) {
        const map = loadNotifiedMap();
        return Boolean(map && map[String(reminderId)]);
    }

    function showReminderNotification(reminder) {
        const title = `${reminder.reminder_type_label || "Reminder"}`;
        const parts = [];
        if (reminder.title) {
            parts.push(reminder.title);
        }
        if (reminder.time_label) {
            parts.push(reminder.time_label);
        }
        if (reminder.notes) {
            parts.push(reminder.notes);
        }

        try {
            const notification = new Notification(title, {
                body: parts.join("\n"),
                tag: `reminder-${reminder.id}`,
                renotify: false,
            });
            notification.onclick = function () {
                try {
                    window.focus();
                } catch (_err) {
                    // ignore
                }
                window.location.href = remindersPageUrl;
            };
        } catch (_err) {
            // Ignore notification failures.
        }
    }

    async function pollDueReminders() {
        if (!canUseNotifications() || Notification.permission !== "granted") {
            return;
        }

        let response;
        try {
            response = await fetch(dueUrl, { credentials: "same-origin" });
        } catch (_err) {
            return;
        }

        if (!response.ok) {
            return;
        }

        let payload;
        try {
            payload = await response.json();
        } catch (_err) {
            return;
        }

        if (!payload || !payload.ok || !Array.isArray(payload.reminders)) {
            return;
        }

        payload.reminders.forEach((reminder) => {
            if (!reminder || reminder.is_completed) {
                return;
            }
            if (!reminder.id || hasNotified(reminder.id)) {
                return;
            }
            showReminderNotification(reminder);
            markNotified(reminder.id);
        });
    }

    let pollTimer = null;
    function startPolling() {
        if (pollTimer) {
            return;
        }
        pollDueReminders();
        pollTimer = window.setInterval(pollDueReminders, pollIntervalMs);
    }

    async function enableNotifications() {
        if (!canUseNotifications()) {
            updateUi();
            return;
        }

        try {
            const permission = await Notification.requestPermission();
            if (permission === "granted") {
                startPolling();
            }
        } catch (_err) {
            // ignore
        } finally {
            updateUi();
        }
    }

    function updateUi() {
        setStatus(permissionLabel());

        const enabled = canUseNotifications() && Notification.permission === "granted";
        testButtons.forEach((button) => {
            button.disabled = !enabled;
            button.setAttribute("aria-disabled", String(!enabled));
            button.classList.toggle("opacity-50", !enabled);
            button.classList.toggle("cursor-not-allowed", !enabled);
        });
    }

    enableButtons.forEach((button) => {
        button.addEventListener("click", enableNotifications);
    });

    testButtons.forEach((button) => {
        button.addEventListener("click", function () {
            if (!canUseNotifications() || Notification.permission !== "granted") {
                return;
            }
            try {
                const notification = new Notification("Reminder notifications enabled", {
                    body: "You will see pop-ups when reminders are due (while a tab is open).",
                    tag: "reminder-test",
                });
                notification.onclick = function () {
                    window.location.href = remindersPageUrl;
                };
            } catch (_err) {
                // ignore
            }
        });
    });

    updateUi();
    if (canUseNotifications() && Notification.permission === "granted") {
        startPolling();
    }
})();

