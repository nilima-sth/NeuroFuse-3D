/* Shared form controls: native values remain in the form for progressive enhancement. */
(function () {
    "use strict";

    function closeDropdown(wrapper) {
        const trigger = wrapper.querySelector("[data-nf-select-trigger]");
        const menu = wrapper.querySelector("[data-nf-select-menu]");
        if (!trigger || !menu) return;
        trigger.setAttribute("aria-expanded", "false");
        menu.hidden = true;
        wrapper.classList.remove("is-open");
    }

    function closeOtherDropdowns(except) {
        document.querySelectorAll(".nf-select.is-open").forEach((wrapper) => {
            if (wrapper !== except) closeDropdown(wrapper);
        });
    }

    function enhanceSelect(select) {
        if (!select || select.dataset.nfEnhanced === "true" || !select.options.length) return;
        select.dataset.nfEnhanced = "true";

        const wrapper = document.createElement("div");
        wrapper.className = "nf-select";
        wrapper.dataset.nfSelect = "true";
        select.parentNode.insertBefore(wrapper, select);
        wrapper.appendChild(select);
        select.classList.add("nf-select__native");

        const trigger = document.createElement("button");
        trigger.type = "button";
        trigger.className = "nf-select__trigger";
        trigger.setAttribute("data-nf-select-trigger", "true");
        trigger.setAttribute("aria-haspopup", "listbox");
        trigger.setAttribute("aria-expanded", "false");
        trigger.setAttribute("aria-label", select.getAttribute("aria-label") || select.name || "Choose an option");

        const menu = document.createElement("div");
        menu.className = "nf-select__menu";
        menu.setAttribute("data-nf-select-menu", "true");
        menu.setAttribute("role", "listbox");
        menu.hidden = true;

        const label = document.createElement("span");
        label.className = "nf-select__label";
        const chevron = document.createElement("i");
        chevron.className = "fas fa-chevron-down nf-select__chevron";
        chevron.setAttribute("aria-hidden", "true");
        trigger.append(label, chevron);
        wrapper.append(trigger, menu);

        function renderOptions() {
            menu.replaceChildren();
            Array.from(select.options).forEach((option) => {
                const item = document.createElement("button");
                item.type = "button";
                item.className = "nf-select__option";
                item.textContent = option.textContent;
                item.dataset.value = option.value;
                item.setAttribute("role", "option");
                item.setAttribute("aria-selected", option.selected ? "true" : "false");
                item.disabled = option.disabled;
                item.addEventListener("click", () => {
                    select.value = option.value;
                    select.dispatchEvent(new Event("change", { bubbles: true }));
                    renderOptions();
                    closeDropdown(wrapper);
                    trigger.focus();
                });
                menu.appendChild(item);
            });
            const selected = select.options[select.selectedIndex];
            label.textContent = selected ? selected.textContent : "Select an option";
            trigger.classList.toggle("is-placeholder", !selected || selected.value === "");
        }

        trigger.addEventListener("click", () => {
            const opening = menu.hidden;
            closeOtherDropdowns(wrapper);
            menu.hidden = !opening;
            trigger.setAttribute("aria-expanded", opening ? "true" : "false");
            wrapper.classList.toggle("is-open", opening);
        });
        trigger.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                closeDropdown(wrapper);
            }
        });
        select.addEventListener("change", renderOptions);
        renderOptions();
    }

    function enhanceAll(root) {
        (root || document).querySelectorAll("select:not([data-nf-native])").forEach(enhanceSelect);
    }

    function enhanceDateInput(input) {
        if (!input || input.dataset.nfDateEnhanced === "true") return;
        input.dataset.nfDateEnhanced = "true";

        const wrapper = document.createElement("div");
        wrapper.className = "nf-date-picker";
        input.parentNode.insertBefore(wrapper, input);
        wrapper.appendChild(input);
        input.classList.add("nf-date-picker__native");

        const trigger = document.createElement("button");
        trigger.type = "button";
        trigger.className = "nf-date-picker__trigger";
        trigger.setAttribute("aria-haspopup", "dialog");
        trigger.setAttribute("aria-expanded", "false");

        const label = document.createElement("span");
        const icon = document.createElement("i");
        icon.className = "fas fa-calendar-days";
        icon.setAttribute("aria-hidden", "true");
        trigger.append(label, icon);

        const popover = document.createElement("div");
        popover.className = "nf-calendar";
        popover.hidden = true;
        popover.setAttribute("role", "dialog");
        wrapper.append(trigger, popover);

        const isDateTime = input.type === "datetime-local";
        let visibleMonth = input.value ? new Date(`${input.value.slice(0, 10)}T12:00:00`) : new Date();
        if (Number.isNaN(visibleMonth.getTime())) visibleMonth = new Date();

        function isoDate(date) {
            const year = date.getFullYear();
            const month = String(date.getMonth() + 1).padStart(2, "0");
            const day = String(date.getDate()).padStart(2, "0");
            return `${year}-${month}-${day}`;
        }

        function displayDate(value) {
            if (!value) return isDateTime ? "Choose date and time" : "Choose a date";
            const date = new Date(`${value.slice(0, 10)}T12:00:00`);
            if (Number.isNaN(date.getTime())) return isDateTime ? "Choose date and time" : "Choose a date";
            const dateLabel = date.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
            if (!isDateTime) return dateLabel;
            const time = value.slice(11, 16);
            return `${dateLabel} ${time || "09:00"}`;
        }

        function renderCalendar() {
            const year = visibleMonth.getFullYear();
            const month = visibleMonth.getMonth();
            const firstDay = new Date(year, month, 1).getDay();
            const daysInMonth = new Date(year, month + 1, 0).getDate();
            const monthLabel = visibleMonth.toLocaleDateString(undefined, { month: "long", year: "numeric" });
            popover.replaceChildren();

            const header = document.createElement("div");
            header.className = "nf-calendar__header";
            const title = document.createElement("strong");
            title.textContent = monthLabel;
            const controls = document.createElement("div");
            [
                ["Previous month", -1, "fa-chevron-left"],
                ["Next month", 1, "fa-chevron-right"]
            ].forEach(([aria, delta, iconName]) => {
                const button = document.createElement("button");
                button.type = "button";
                button.className = "nf-calendar__nav";
                button.setAttribute("aria-label", aria);
                button.innerHTML = `<i class="fas ${iconName}" aria-hidden="true"></i>`;
                button.addEventListener("click", (event) => {
                    // renderCalendar replaces this button before the document's
                    // outside-click handler runs; keep navigation clicks inside.
                    event.stopPropagation();
                    visibleMonth = new Date(year, month + delta, 1);
                    renderCalendar();
                });
                controls.appendChild(button);
            });
            header.append(title, controls);
            popover.appendChild(header);

            const grid = document.createElement("div");
            grid.className = "nf-calendar__grid";
            ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"].forEach((day) => {
                const heading = document.createElement("span");
                heading.className = "nf-calendar__weekday";
                heading.textContent = day;
                grid.appendChild(heading);
            });
            for (let index = 0; index < firstDay; index += 1) grid.appendChild(document.createElement("span"));
            for (let day = 1; day <= daysInMonth; day += 1) {
                const date = new Date(year, month, day);
                const value = isoDate(date);
                const button = document.createElement("button");
                button.type = "button";
                button.className = "nf-calendar__day";
                button.textContent = String(day);
                button.disabled = (input.min && value < input.min) || (input.max && value > input.max);
                button.setAttribute("aria-label", date.toLocaleDateString());
                button.setAttribute("aria-pressed", value === input.value ? "true" : "false");
                button.addEventListener("click", () => {
                    const time = isDateTime ? (input.value.slice(11, 16) || "09:00") : "";
                    input.value = isDateTime ? `${value}T${time}` : value;
                    input.dispatchEvent(new Event("change", { bubbles: true }));
                    renderTrigger();
                    closeCalendar();
                });
                grid.appendChild(button);
            }
            popover.appendChild(grid);

            if (isDateTime) {
                const timeRow = document.createElement("label");
                timeRow.className = "nf-calendar__time";
                timeRow.textContent = "Time";
                const timeInput = document.createElement("input");
                timeInput.type = "time";
                timeInput.value = input.value.slice(11, 16) || "09:00";
                timeInput.addEventListener("change", () => {
                    if (input.value) input.value = `${input.value.slice(0, 10)}T${timeInput.value}`;
                    renderTrigger();
                });
                timeRow.appendChild(timeInput);
                popover.appendChild(timeRow);
            }
        }

        function renderTrigger() {
            label.textContent = displayDate(input.value);
            trigger.classList.toggle("is-placeholder", !input.value);
        }

        function closeCalendar() {
            popover.hidden = true;
            trigger.setAttribute("aria-expanded", "false");
            wrapper.classList.remove("is-open");
        }

        trigger.addEventListener("click", () => {
            document.querySelectorAll(".nf-date-picker.is-open, .nf-select.is-open").forEach((element) => {
                if (element !== wrapper) element.classList.remove("is-open");
            });
            const opening = popover.hidden;
            popover.hidden = !opening;
            trigger.setAttribute("aria-expanded", opening ? "true" : "false");
            wrapper.classList.toggle("is-open", opening);
            if (opening) renderCalendar();
        });
        input.addEventListener("change", renderTrigger);
        renderTrigger();
        renderCalendar();
    }

    function enhanceControls(root) {
        const scope = root || document;
        scope.querySelectorAll("select:not([data-nf-native])").forEach((select) => {
            try {
                enhanceSelect(select);
            } catch (error) {
                delete select.dataset.nfEnhanced;
                console.error("NeuroFuse select enhancement failed", error);
            }
        });
        scope.querySelectorAll("input[type='date']:not([data-nf-native]), input[type='datetime-local']:not([data-nf-native])").forEach((input) => {
            try {
                enhanceDateInput(input);
            } catch (error) {
                delete input.dataset.nfDateEnhanced;
                console.error("NeuroFuse date picker enhancement failed", error);
            }
        });
    }

    function init() {
        enhanceControls(document);
        document.documentElement.dataset.nfControlsReady = "true";
        const observer = new MutationObserver((mutations) => {
            mutations.forEach((mutation) => mutation.addedNodes.forEach((node) => {
                if (node.nodeType === Node.ELEMENT_NODE) enhanceControls(node);
            }));
        });
        observer.observe(document.body, { childList: true, subtree: true });
        document.addEventListener("click", (event) => {
            if (!event.target.closest(".nf-select, .nf-date-picker")) {
                document.querySelectorAll(".nf-select.is-open").forEach(closeDropdown);
                document.querySelectorAll(".nf-date-picker.is-open").forEach((wrapper) => {
                    const popup = wrapper.querySelector(".nf-calendar");
                    const trigger = wrapper.querySelector(".nf-date-picker__trigger");
                    if (popup && trigger) {
                        popup.hidden = true;
                        trigger.setAttribute("aria-expanded", "false");
                        wrapper.classList.remove("is-open");
                    }
                });
            }
        });
    }

    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
    else init();
    window.addEventListener("load", init, { once: true });
})();
